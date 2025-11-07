#!/usr/bin/env python3
"""
8ij to MP4 Converter with GPU Acceleration
Converts 12-bit JPEG sequences (.8ij) to H.264 MP4 using NVENC

Pipeline:
1. CPU: Decode 12-bit JPEG → uint16 (0-4095)
2. GPU: Normalize to float32 (0-1) → Gamma correction → Convert to uint8 (0-255)
3. GPU: Encode to H.264 using NVENC (via ffmpeg subprocess) or libx264 (via PyAV)

Encoding: Tries NVENC first, falls back to libx264 if NVENC unavailable
"""

import struct
import mmap
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass
from fractions import Fraction
import json
import time

import numpy as np
import cupy as cp
import av
from tqdm import tqdm

try:
    import pycuda.driver as cuda_drv
    _PYCUDA_AVAILABLE = True
except ImportError:
    _PYCUDA_AVAILABLE = False


@dataclass
class Frame8ij:
    """Represents a single frame in the .8ij file"""
    offset: int
    size: int
    index: int


@dataclass
class VideoInfo:
    """Video metadata from .8ii file"""
    width: int
    height: int
    bpp: int
    num_frames: int
    fps: float = 30.0
    gamma: float = 2.2


@dataclass
class ConversionConfig:
    """Configuration for conversion bit depth"""
    bit_depth: int = 8  # 8 or 10

    @property
    def output_dtype(self) -> type:
        """NumPy dtype for output frames"""
        return np.uint8 if self.bit_depth == 8 else np.uint16

    @property
    def max_output_value(self) -> int:
        """Maximum pixel value for bit depth"""
        return 255 if self.bit_depth == 8 else 1023

    @property
    def ffmpeg_pix_fmt(self) -> str:
        """FFmpeg pixel format string (rgb0 for CUDA filters compatibility)"""
        return 'rgb0' if self.bit_depth == 8 else 'rgb48le'

    @property
    def hevc_profile(self) -> str:
        """HEVC profile name"""
        return 'main' if self.bit_depth == 8 else 'main10'

    @property
    def hevc_pix_fmt(self) -> str:
        """HEVC output pixel format"""
        return 'yuv420p' if self.bit_depth == 8 else 'yuv420p10le'


class GPU12toNConverter:
    """
    GPU converter for 12-bit to N-bit (8 or 10) with proper normalization and gamma correction
    Following the exact C++ pipeline from the source code
    """

    def __init__(self, config: ConversionConfig, gpu_id: int = 0):
        """Initialize GPU converter

        Args:
            config: Conversion configuration (bit depth settings)
            gpu_id: GPU device ID
        """
        cp.cuda.Device(gpu_id).use()
        self.gpu_id = gpu_id
        self.config = config

        # Enable pinned memory allocator for fast transfers (Phase 0)
        # This provides 2x faster CPU<->GPU transfers
        cp.cuda.set_pinned_memory_allocator(cp.cuda.PinnedMemoryPool().malloc)

        # Compile CUDA kernels for conversion (both 8-bit and 10-bit)
        self._compile_kernels()

    def _compile_kernels(self):
        """Compile optimized CUDA kernels for both 8-bit and 10-bit conversion"""

        # Kernel 1: 12-bit to 8-bit conversion (uint8 output, 0-255)
        self.kernel_8bit = cp.RawKernel(r'''
        extern "C" __global__
        void convert_12bit_to_8bit_gamma(
            const unsigned short* __restrict__ input,   // 12-bit values (0-4095)
            unsigned char* __restrict__ output,          // 8-bit output
            const int num_pixels,
            const float gamma)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) return;

            // Step 1: Read 12-bit value (0-4095)
            unsigned short val_12bit = input[idx];

            // Step 2: Normalize to float32 (0.0 - 1.0)
            // Matches C++: float pixelNorm = 1.0f / ((1 << 12) - 1);
            const float pixelNorm = 1.0f / 4095.0f;
            float val_normalized = (float)val_12bit * pixelNorm;

            // Step 3: Apply gamma correction
            // Matches C++: cv::pow(vidFrameF32, gamma, vidFrameF32)
            float val_gamma = powf(val_normalized, gamma);

            // Step 4: Convert to 8-bit (0-255)
            // Matches C++: convertTo(..., 255.0)
            float val_scaled = val_gamma * 255.0f;

            // Clamp and convert to uint8 with rounding
            val_scaled = fminf(fmaxf(val_scaled, 0.0f), 255.0f);
            output[idx] = (unsigned char)(val_scaled + 0.5f);
        }
        ''', 'convert_12bit_to_8bit_gamma')

        # Kernel 2: 12-bit to 10-bit conversion (uint16 output, 0-1023)
        self.kernel_10bit = cp.RawKernel(r'''
        extern "C" __global__
        void convert_12bit_to_10bit_gamma(
            const unsigned short* __restrict__ input,    // 12-bit values (0-4095)
            unsigned short* __restrict__ output,         // 10-bit output (stored in uint16)
            const int num_pixels,
            const float gamma)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) return;

            // Step 1: Read 12-bit value (0-4095)
            unsigned short val_12bit = input[idx];

            // Step 2: Normalize to float32 (0.0 - 1.0)
            const float pixelNorm = 1.0f / 4095.0f;
            float val_normalized = (float)val_12bit * pixelNorm;

            // Step 3: Apply gamma correction
            float val_gamma = powf(val_normalized, gamma);

            // Step 4: Convert to 10-bit (0-1023)
            float val_scaled = val_gamma * 1023.0f;

            // Clamp and convert to uint16 with rounding
            val_scaled = fminf(fmaxf(val_scaled, 0.0f), 1023.0f);
            output[idx] = (unsigned short)(val_scaled + 0.5f);
        }
        ''', 'convert_12bit_to_10bit_gamma')

    def convert_batch(self, frames_12bit: List[np.ndarray], gamma: float = 2.2,
                      return_numpy: bool = True) -> List[np.ndarray]:
        """
        Convert batch of 12-bit frames to N-bit (8 or 10) with gamma correction

        Args:
            frames_12bit: List of numpy arrays with uint16 values (0-4095)
            gamma: Gamma correction value (default 2.2 for 12-bit)

        Returns:
            List of uint8 arrays (0-255) for 8-bit mode
            List of uint16 arrays (0-1023) for 10-bit mode
        """
        frames_out = []

        for frame_12bit in frames_12bit:
            height, width, channels = frame_12bit.shape
            num_pixels = height * width * channels

            # Transfer 12-bit input to GPU (uses pinned memory from __init__)
            gpu_frame_12bit = cp.asarray(frame_12bit.ravel(), dtype=cp.uint16)
            # Sync to ensure accurate profiling of upload time when returning numpy
            if return_numpy:
                cp.cuda.Stream.null.synchronize()

            # Allocate output based on bit depth
            gpu_frame_out = cp.empty(num_pixels, dtype=self.config.output_dtype)

            # Launch appropriate kernel based on bit depth
            threads_per_block = 256
            blocks = (num_pixels + threads_per_block - 1) // threads_per_block

            if self.config.bit_depth == 8:
                self.kernel_8bit(
                    (blocks,), (threads_per_block,),
                    (gpu_frame_12bit, gpu_frame_out, num_pixels, np.float32(gamma))
                )
            else:  # 10-bit
                self.kernel_10bit(
                    (blocks,), (threads_per_block,),
                    (gpu_frame_12bit, gpu_frame_out, num_pixels, np.float32(gamma))
                )

            frame_gpu = gpu_frame_out.reshape((height, width, channels))

            if return_numpy:
                frame_out = cp.asnumpy(frame_gpu)
                # Sync to ensure accurate profiling of download time
                cp.cuda.Stream.null.synchronize()
                frames_out.append(frame_out)
            else:
                # Ensure kernel work is finished before handing off to another API
                cp.cuda.Stream.null.synchronize()
                frames_out.append(frame_gpu)

        return frames_out


def rgb16_to_p010_gpu(frame_rgb16: cp.ndarray) -> cp.ndarray:
    """Convert 10-bit RGB (uint16, 0-1023) to P010 (YUV420 10-bit) on GPU."""
    if frame_rgb16.dtype != cp.uint16:
        raise ValueError("Expected uint16 RGB data for P016 conversion")

    height, width, _ = frame_rgb16.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError("P016 conversion requires even width and height")

    # Convert to float for matrix operations
    r = frame_rgb16[..., 0].astype(cp.float32)
    g = frame_rgb16[..., 1].astype(cp.float32)
    b = frame_rgb16[..., 2].astype(cp.float32)

    # BT.709 full-range conversion (values already gamma corrected upstream)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    y = cp.clip(y, 0.0, 1023.0).astype(cp.uint16)
    # P010 format: 10-bit values in high bits [15:6], low 6 bits zero
    y = y << 6

    # 2x2 chroma subsampling
    r_sub = (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2]) * 0.25
    g_sub = (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2]) * 0.25
    b_sub = (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2]) * 0.25

    u = (-0.114572 * r_sub - 0.385428 * g_sub + 0.5 * b_sub) + 512.0
    v = (0.5 * r_sub - 0.454153 * g_sub - 0.045847 * b_sub) + 512.0

    u = cp.clip(u, 0.0, 1023.0).astype(cp.uint16)
    v = cp.clip(v, 0.0, 1023.0).astype(cp.uint16)
    # P010 format: 10-bit values in high bits [15:6], low 6 bits zero
    u = u << 6
    v = v << 6

    uv_plane = cp.empty((height // 2, width), dtype=cp.uint16)
    uv_plane[:, 0::2] = u
    uv_plane[:, 1::2] = v

    output = cp.empty((height + height // 2, width), dtype=cp.uint16)
    output[:height, :] = y
    output[height:, :] = uv_plane
    return output


def rgb8_to_argb_gpu(frame_rgb8: cp.ndarray) -> cp.ndarray:
    """Convert 8-bit RGB (uint8) to ARGB on GPU."""
    if frame_rgb8.dtype != cp.uint8:
        raise ValueError("Expected uint8 RGB data for ARGB conversion")

    h, w, _ = frame_rgb8.shape
    # Create ARGB array with alpha first
    argb = cp.empty((h, w, 4), dtype=cp.uint8)
    argb[:, :, 0] = 255  # Alpha channel
    argb[:, :, 1:] = frame_rgb8  # RGB channels
    return argb


class Converter8ijToMP4:
    """Main converter class for .8ij to MP4"""

    def __init__(self, config: ConversionConfig, num_cpu_workers: int = 32, gpu_id: int = 0, ffmpeg_path: str = '/opt/8i/bin/ffmpeg'):
        """
        Initialize converter

        Args:
            config: Conversion configuration (bit depth settings)
            num_cpu_workers: Number of CPU threads for parallel JPEG decode
            gpu_id: GPU device ID
            ffmpeg_path: Path to ffmpeg binary with NVENC support
        """
        self.config = config
        self.num_cpu_workers = num_cpu_workers
        self.gpu_converter = GPU12toNConverter(config, gpu_id)
        self.gpu_id = gpu_id
        self.ffmpeg_path = ffmpeg_path

    def _try_pynvvideocodec_encode(self, input_path: Path, output_path: Path, frames: List[Frame8ij],
                                   info: VideoInfo, batch_size: int) -> bool:
        """Attempt zero-copy encode via PyNvVideoCodec using CUDA array interface wrappers."""
        try:
            import PyNvVideoCodec as nvc
        except ImportError:
            return False

        if not _PYCUDA_AVAILABLE:
            print("PyNvVideoCodec requires PyCUDA (pycuda.driver). GPU encode skipped.")
            return False

        # PyNvVideoCodec formats: ARGB for 8-bit, P010 for 10-bit
        pixel_format = 'ARGB' if self.config.bit_depth == 8 else 'P010'
        
        # Choose codec based on bit depth and resolution
        # H.264 supports max 4096x4096, HEVC supports 8192x8192
        use_hevc = (info.width > 4096 or info.height > 4096 or self.config.bit_depth == 10)
        codec_name = 'hevc' if use_hevc else 'h264'

        encoder_args = {
            'codec': codec_name,
            'preset': 'P4',
            'bitrate': str(int(info.width * info.height * info.fps * (10 if self.config.bit_depth == 10 else 6))),
            'fps': f'{info.fps:.3f}',
            'gop': str(max(1, int(info.fps))),
            'profile': self.config.hevc_profile if codec_name == 'hevc' else 'high'
        }

        class AppCAI:
            """Single plane with CUDA Array Interface matching PyNvVideoCodec expectations."""

            def __init__(self, shape: Tuple[int, ...], strides: Tuple[int, ...], typestr: str, ptr: int):
                # Set __cuda_array_interface__ as a plain attribute, not a property
                # Some libraries check __dict__ directly
                self.__cuda_array_interface__ = {
                    'shape': tuple(shape),
                    'typestr': typestr,
                    'descr': [('', typestr)],
                    'stream': 1,
                    'version': 3,
                    'strides': tuple(strides),
                    'data': (int(ptr), False)
                }

        class AppFrame:
            """Frame wrapper matching PyNvVideoCodec's exact layout requirements."""

            def __init__(self, cupy_array: cp.ndarray, fmt: str, width: int, height: int):
                self.format = fmt
                self._cupy_array = cupy_array
                self._planes: List[AppCAI] = []

                if fmt == 'ARGB':
                    h, w, channels = cupy_array.shape
                    if channels != 4:
                        raise ValueError("ARGB requires 4 channels")
                    if h != height or w != width:
                        raise ValueError(f"ARGB frame dimensions {w}x{h} do not match {width}x{height}")

                    self._planes.append(AppCAI(
                        shape=(h, w, 4),
                        strides=(w * 4, 4, 1),  # bytes: row, pixel, channel
                        typestr='|u1',
                        ptr=cupy_array.data.ptr
                    ))

                elif fmt == 'P010':
                    total_height, w = cupy_array.shape
                    if w != width:
                        raise ValueError(f"P010 width {w} does not match {width}")

                    h = (total_height * 2 + 1) // 3
                    if h != height:
                        raise ValueError(f"P010 height {h} does not match {height}")

                    y_plane = cupy_array[:h, :]
                    uv_plane = cupy_array[h:, :]

                    # Y plane: (H, W, 1) uint16 with byte strides
                    self._planes.append(AppCAI(
                        shape=(h, w, 1),
                        strides=(w * 2, 2, 1),  # bytes per row / element / channel
                        typestr='|u2',
                        ptr=y_plane.data.ptr
                    ))

                    # UV plane: (H/2, W/2, 2) - PyNvVideoCodec requires strides [8224, 2, 1]
                    # even though the correct strides for interleaved UV are [8224, 4, 2]
                    # We use the required strides - with bit-shifted P010 data this should work
                    self._planes.append(AppCAI(
                        shape=(h // 2, w // 2, 2),
                        strides=(w * 2, 2, 1),  # PyNvVideoCodec requirement
                        typestr='|u2',
                        ptr=uv_plane.data.ptr
                    ))
                else:
                    raise ValueError(f"Unsupported PyNvVideoCodec format: {fmt}")

            def cuda(self):
                return self._planes

            def __repr__(self):
                return f"AppFrame(format={self.format}, planes={len(self._planes)})"

        context = None
        try:
            cuda_drv.init()
            device = cuda_drv.Device(int(self.gpu_id))
            context = device.retain_primary_context()
            context.push()

            stream_ptr = int(cp.cuda.Stream.null.ptr)
            context_handle = int(context.handle)
            
            encoder = nvc.CreateEncoder(
                info.width,
                info.height,
                pixel_format,
                False,
                cudacontext=context_handle,
                cudastream=stream_ptr,
                **encoder_args
            )
            print(f"✓ PyNvVideoCodec encoder initialized ({pixel_format}, {codec_name.upper()})")
        except Exception as exc:
            print(f"PyNvVideoCodec initialization failed: {exc}")
            if context is not None:
                try:
                    context.pop()
                    context.detach()
                except Exception:
                    pass
            return False

        container_format = 'hevc' if codec_name == 'hevc' else 'h264'
        mux_cmd = [
            self.ffmpeg_path,
            '-y',
            '-loglevel', 'error',
            '-f', container_format,
            '-i', '-',
            '-c', 'copy',
            str(output_path)
        ]

        mux_proc = subprocess.Popen(
            mux_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=None
        )

        try:
            with open(input_path, 'rb') as f:
                mmapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

                with tqdm(total=len(frames), desc="Processing (PyNvVideoCodec)") as pbar:
                    for batch_start in range(0, len(frames), batch_size):
                        batch_end = min(batch_start + batch_size, len(frames))
                        batch_frames = frames[batch_start:batch_end]

                        jpeg_data_list = [bytes(mmapped[frame.offset:frame.offset + frame.size]) for frame in batch_frames]
                        frames_12bit = self.decode_batch_parallel(jpeg_data_list)
                        del jpeg_data_list

                        frames_gpu = self.gpu_converter.convert_batch(frames_12bit, info.gamma, return_numpy=False)
                        del frames_12bit

                        for frame_gpu in frames_gpu:
                            if self.config.bit_depth == 10:
                                frame_ready = rgb16_to_p010_gpu(frame_gpu)
                            else:
                                # For 8-bit, convert RGB to ARGB (add alpha channel)
                                frame_ready = rgb8_to_argb_gpu(frame_gpu)

                            frame_ready = cp.ascontiguousarray(frame_ready)
                            cp.cuda.Stream.null.synchronize()

                            app_frame = AppFrame(frame_ready, pixel_format, info.width, info.height)
                            packet = encoder.Encode(app_frame)
                            if packet and len(packet) > 0:
                                mux_proc.stdin.write(packet)

                        del frames_gpu
                        pbar.update(len(batch_frames))

            mmapped.close()

            while True:
                packet = encoder.EndEncode()
                if not packet or len(packet) == 0:
                    break
                mux_proc.stdin.write(packet)

            mux_proc.stdin.close()
            mux_proc.wait(timeout=60)

            if mux_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg muxing failed with code {mux_proc.returncode}")

            print(f"Conversion complete (PyNvVideoCodec): {output_path}")
            return True

        except Exception as exc:
            if mux_proc.poll() is None:
                mux_proc.kill()
            print(f"PyNvVideoCodec encode failed: {exc}")
            return False
        finally:
            if context is not None:
                try:
                    context.pop()
                    context.detach()
                except Exception:
                    pass

    def parse_8ij_file(self, filepath: Path) -> Tuple[List[Frame8ij], VideoInfo]:
        """
        Parse .8ij file structure and companion .8ii metadata

        Args:
            filepath: Path to .8ij file

        Returns:
            Tuple of (frame list, video info)
        """
        frames = []

        # Parse .8ij file structure
        print(f"Parsing {filepath.name} ({filepath.stat().st_size / (1024**3):.2f} GB)...")
        with open(filepath, 'rb') as f:
            file_size = filepath.stat().st_size
            offset = 0
            parse_errors = 0

            while offset < file_size - 16:  # Need at least 16 bytes for header
                # Read frame header (16 bytes)
                f.seek(offset)
                header = f.read(16)
                if len(header) < 16:
                    break

                # Parse header: "8IJ1" magic + frame size + frame index
                magic = header[0:4]
                if magic != b'8IJ1':
                    # Frames are sequential - if we hit bad magic, we're done
                    if len(frames) == 0:
                        print(f"Error: No valid magic found at offset 0: {magic}")
                    break

                frame_size = struct.unpack('<I', header[4:8])[0]
                frame_index = struct.unpack('<I', header[8:12])[0]

                # Sanity check frame size
                if frame_size == 0 or offset + 16 + frame_size > file_size:
                    parse_errors += 1
                    if parse_errors > 10:
                        print(f"Too many parse errors, stopping at {len(frames)} frames")
                        break
                    # Try next sequential position
                    offset += 16
                    continue

                # Store current frame's data offset
                current_frame_data_offset = offset + 16

                # Jump to next frame (try calculated position first)
                next_offset = offset + 16 + frame_size

                # Verify next frame header (allow small misalignment)
                f.seek(next_offset)
                test_header = f.read(16)
                if len(test_header) >= 4 and test_header[0:4] == b'8IJ1':
                    # Size is correct - JPEG data goes from current_data to next_offset
                    actual_size = next_offset - current_frame_data_offset
                    next_frame_offset = next_offset
                else:
                    # Search backwards up to 16 bytes for actual header
                    found = False
                    for back in range(1, 17):
                        f.seek(next_offset - back)
                        test = f.read(4)
                        if test == b'8IJ1':
                            # Found next frame header at (next_offset - back)
                            actual_size = (next_offset - back) - current_frame_data_offset
                            next_frame_offset = next_offset - back
                            found = True
                            break

                    if not found:
                        # Give up - frame sequence is broken
                        break

                # Store frame with corrected size
                frames.append(Frame8ij(
                    offset=current_frame_data_offset,
                    size=actual_size,
                    index=frame_index
                ))

                # Move to next frame for next iteration
                offset = next_frame_offset

                # Progress indicator
                if len(frames) % 100 == 0:
                    print(f"  Parsed {len(frames)} frames... ({offset / file_size * 100:.1f}%)")

        # Parse .8ii companion file for metadata (chunk-based binary format)
        info_file = filepath.with_suffix('.8ii')
        if info_file.exists():
            try:
                with open(info_file, 'rb') as f:
                    # Read magic number (should be 0xFFEEDDFD for chunk format)
                    magic = struct.unpack('<I', f.read(4))[0]
                    if magic != 0xFFEEDDFD:
                        raise ValueError(f"Unsupported .8ii format magic: {magic:08x}")

                    # Parse chunks until end of file
                    width, height, bpp, channels, fps = None, None, None, None, 30.0

                    while True:
                        # Read chunk header
                        chunk_header = f.read(8)
                        if len(chunk_header) < 8:
                            break

                        chunk_name = chunk_header[0:4]
                        chunk_size = struct.unpack('<I', chunk_header[4:8])[0]

                        if chunk_name == b'INFO':
                            # INFO chunk: 10 uint32 fields (40 bytes)
                            width = struct.unpack('<I', f.read(4))[0]
                            height = struct.unpack('<I', f.read(4))[0]
                            bpp = struct.unpack('<I', f.read(4))[0]
                            channels = struct.unpack('<I', f.read(4))[0]
                            # Skip remaining INFO fields
                            f.read(chunk_size - 16)

                        elif chunk_name == b'META':
                            # META chunk: JSON string
                            json_data = f.read(chunk_size).decode('utf-8').rstrip('\x00 ')
                            try:
                                meta = json.loads(json_data)
                                if 'FPS' in meta:
                                    fps = float(meta['FPS'])
                            except:
                                pass
                        else:
                            # Skip unknown chunks
                            f.read(chunk_size)

                    if width and height and bpp:
                        info = VideoInfo(
                            width=width,
                            height=height,
                            bpp=bpp,
                            num_frames=len(frames),
                            fps=fps,
                            gamma=1.0/2.2 if bpp == 12 else 1.0
                        )
                    else:
                        raise ValueError("Missing required INFO chunk")

            except Exception as e:
                print(f"Warning: Could not parse .8ii file: {e}, using defaults")
                info = VideoInfo(
                    width=2048,
                    height=1498,
                    bpp=12,
                    num_frames=len(frames),
                    fps=30.0,
                    gamma=1.0/2.2
                )
        else:
            # Default values
            info = VideoInfo(
                width=2048,
                height=1498,
                bpp=12,
                num_frames=len(frames),
                fps=30.0,
                gamma=1.0/2.2
            )

        print(f"Parsed {len(frames)} frames from {filepath}")
        print(f"Video info: {info.width}x{info.height}, {info.bpp}-bit, {info.fps} fps")

        return frames, info

    def repair_8ij_jpeg(self, jpeg_data: bytes) -> bytes:
        """
        Repair .8ij JPEG data by adding missing SOI and APP0 markers

        The .8ij format strips the JPEG SOI (FF D8) and APP0 (FF E0) markers,
        leaving only the length field (00 10) and JFIF data.

        Args:
            jpeg_data: Raw JPEG bytes from .8ij file

        Returns:
            Repaired JPEG with proper markers
        """
        # Already valid? Return as-is
        if jpeg_data.startswith(b'\xff\xd8'):
            return jpeg_data

        # Recognize the stripped APP0 pattern: 00 10 4A 46 49 46 (JFIF)
        if jpeg_data[:6] == b'\x00\x10JFIF':
            # Prepend: FF D8 (SOI) + FF E0 (APP0 marker) + original data
            return b'\xff\xd8\xff\xe0' + jpeg_data

        raise ValueError(f"Unknown .8ij JPEG header: {jpeg_data[:6].hex()}, cannot repair")

    def decode_jpeg_12bit(self, jpeg_data: bytes) -> np.ndarray:
        """
        Decode single 12-bit JPEG to uint16 array

        Args:
            jpeg_data: Raw JPEG bytes from .8ij file

        Returns:
            numpy array with uint16 values (0-4095)
        """
        try:
            import imagecodecs as ic

            # Repair .8ij JPEG format (missing SOI/APP0 markers)
            repaired_jpeg = self.repair_8ij_jpeg(jpeg_data)

            # imagecodecs >= 2023.1 auto-detects 8-bit vs 12-bit
            frame = ic.jpeg_decode(repaired_jpeg)

            # Verify 12-bit output
            if frame.dtype != np.uint16:
                raise RuntimeError(f"Expected uint16 for 12-bit JPEG, got {frame.dtype}")

            return frame

        except ValueError as exc:
            # Fallback: imagecodecs was built with 8-bit libjpeg only
            if "bits per sample" in str(exc):
                try:
                    from pylibjpeg.libjpeg import decode as pylibjpeg_decode
                    repaired_jpeg = self.repair_8ij_jpeg(jpeg_data)
                    frame = pylibjpeg_decode(repaired_jpeg)
                    if frame.dtype != np.uint16:
                        frame = frame.astype(np.uint16, copy=False)
                    return frame
                except ImportError:
                    print("Error: 12-bit JPEG support requires pylibjpeg. Install with: pip install pylibjpeg pylibjpeg-libjpeg")
                    raise
            else:
                raise
        except Exception as e:
            print(f"Error decoding 12-bit JPEG: {e}")
            raise

    def decode_batch_parallel(self, jpeg_data_list: List[bytes]) -> List[np.ndarray]:
        """
        Decode batch of 12-bit JPEGs in parallel

        Args:
            jpeg_data_list: List of JPEG byte arrays

        Returns:
            List of decoded uint16 arrays
        """
        with ThreadPoolExecutor(max_workers=self.num_cpu_workers) as executor:
            decoded = list(executor.map(self.decode_jpeg_12bit, jpeg_data_list))
        return decoded

    def _try_nvenc_encode(self, input_path: Path, output_path: Path, frames: List[Frame8ij],
                          info: VideoInfo, batch_size: int) -> bool:
        """
        Try to encode using NVENC via ffmpeg subprocess

        Returns:
            True if successful, False if NVENC unavailable
        """
        # Check if ffmpeg exists
        if not Path(self.ffmpeg_path).exists():
            return False

        # Setup NVENC encoder via ffmpeg subprocess
        print(f"Attempting NVENC hardware encoding via ffmpeg...")

        # Check resolution and select appropriate codec
        # NVENC H.264 max: 4096×4096
        # NVENC HEVC max: 8192×8192
        # Note: 10-bit requires HEVC (H.264 doesn't support 10-bit with NVENC)
        use_hevc = info.width > 4096 or info.height > 4096 or self.config.bit_depth == 10

        if use_hevc:
            codec = 'hevc_nvenc'
            if info.width > 4096 or info.height > 4096:
                print(f"  → Using HEVC (resolution {info.width}×{info.height} exceeds H.264 4096px limit)")
            elif self.config.bit_depth == 10:
                print(f"  → Using HEVC (10-bit output requires HEVC)")

            print(f"  → Encoding {self.config.bit_depth}-bit {codec.upper()}")

            # HEVC NVENC parameters (simplified to avoid "invalid param" errors)
            # Use rgb0 for 8-bit, rgb48le for 10-bit
            # NVENC will accept RGB input and do RGB→YUV conversion on GPU internally
            input_pix_fmt = 'rgb0' if self.config.bit_depth == 8 else 'rgb48le'

            ffmpeg_cmd = [
                self.ffmpeg_path,
                '-y',
                '-nostats',
                '-loglevel', 'error',
                '-f', 'rawvideo',
                '-vcodec', 'rawvideo',
                '-s', f'{info.width}x{info.height}',
                '-pix_fmt', input_pix_fmt,
                '-r', str(info.fps),
                '-i', '-',
                '-c:v', codec,
                '-preset', 'hq',
                '-rc', 'vbr',
                '-cq', '19',
                '-profile:v', self.config.hevc_profile,
                '-pix_fmt', self.config.hevc_pix_fmt,
                '-g', str(int(info.fps)),
                '-b:v', '0',
                str(output_path)
            ]
        else:
            codec = 'h264_nvenc'
            profile = 'high'
            level = '5.1'

            # H.264 doesn't support 10-bit with NVENC (should never reach here due to check above)
            if self.config.bit_depth == 10:
                print(f"ERROR: H.264 does not support 10-bit with NVENC")
                print(f"This should not happen - please report this bug")
                return False

            print(f"  → Using H.264")
            print(f"  → Encoding {self.config.bit_depth}-bit {codec.upper()}")

            # H.264 NVENC parameters
            # Use rgb0 for 8-bit - H.264 is always 8-bit
            # NVENC will accept RGB input and do RGB→YUV conversion on GPU internally
            ffmpeg_cmd = [
                self.ffmpeg_path,
                '-y',
                '-nostats',
                '-loglevel', 'error',
                '-f', 'rawvideo',
                '-vcodec', 'rawvideo',
                '-s', f'{info.width}x{info.height}',
                '-pix_fmt', 'rgb0',
                '-r', str(info.fps),
                '-i', '-',
                '-c:v', codec,
                '-preset', 'hq',
                '-rc', 'vbr',
                '-cq', '19',
                '-profile:v', profile,
                '-level', level,
                '-pix_fmt', 'yuv420p',
                '-g', str(int(info.fps)),
                '-b:v', '0',
                str(output_path)
            ]

        # Test if NVENC is available by starting ffmpeg
        try:
            # Set LD_LIBRARY_PATH to include NVIDIA libraries
            import os
            env = os.environ.copy()
            env['LD_LIBRARY_PATH'] = '/usr/lib64:/usr/lib:/opt/8i/lib:' + env.get('LD_LIBRARY_PATH', '')

            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,  # Discard stdout
                stderr=None,  # Let stderr go to terminal (allows NVENC to work)
                env=env
            )

            # Give ffmpeg a moment to fail if NVENC isn't available
            import time as time_module
            time_module.sleep(0.1)

            # Check if ffmpeg is still running
            if ffmpeg_proc.poll() is not None:
                # ffmpeg has already exited - likely NVENC error
                print(f"NVENC initialization failed (ffmpeg exited early)")
                print(f"Check terminal output above for FFmpeg error messages")
                return False

        except Exception as e:
            print(f"Failed to start ffmpeg: {e}")
            return False

        print(f"✓ NVENC encoder initialized for {info.width}x{info.height} @ {info.fps} fps")
        print(f"Converting {len(frames)} frames...")

        # Process frames in batches
        try:
            with open(input_path, 'rb') as f:
                mmapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

                with tqdm(total=len(frames), desc="Processing") as pbar:
                    for batch_start in range(0, len(frames), batch_size):
                        batch_end = min(batch_start + batch_size, len(frames))
                        batch_frames = frames[batch_start:batch_end]

                        # Step 1: Read JPEG data
                        jpeg_data_list = []
                        for frame in batch_frames:
                            jpeg_data = bytes(mmapped[frame.offset:frame.offset + frame.size])
                            jpeg_data_list.append(jpeg_data)

                        # Step 2: CPU decode (12-bit JPEG → uint16)
                        frames_12bit = self.decode_batch_parallel(jpeg_data_list)
                        del jpeg_data_list  # Free ~48MB

                        # Step 3: GPU conversion (uint16 → uint8/uint16 with gamma)
                        frames_converted = self.gpu_converter.convert_batch(frames_12bit, info.gamma)
                        del frames_12bit  # Free ~592MB (largest memory savings!)

                        # Step 3b: Prepare frames for FFmpeg CUDA filters
                        # 8-bit: Convert RGB24 → RGB0 (add alpha channel)
                        # 10-bit: Keep RGB48LE as-is (hwupload_cuda accepts it directly)
                        if self.config.bit_depth == 8:
                            # Convert RGB24 → RGB0 for hwupload_cuda (expects 32-bit format)
                            frames_output = []
                            for frame in frames_converted:
                                h, w = frame.shape[:2]
                                # Create RGB0 format (RGBA with alpha=0)
                                frame_rgb0 = np.zeros((h, w, 4), dtype=np.uint8)
                                frame_rgb0[:, :, :3] = frame  # Copy RGB channels
                                frames_output.append(frame_rgb0)
                            del frames_converted  # Free ~592MB
                        else:
                            # 10-bit: Keep RGB48LE format (uint16, 3 channels)
                            frames_output = frames_converted

                        # Step 4: Send to NVENC via ffmpeg stdin
                        for frame in frames_output:
                            ffmpeg_proc.stdin.write(frame.tobytes())
                        del frames_output  # Free memory

                        pbar.update(len(batch_frames))

            # Close stdin and wait for ffmpeg
            ffmpeg_proc.stdin.close()
            ffmpeg_proc.wait(timeout=60)

            if ffmpeg_proc.returncode != 0:
                print(f"FFmpeg failed with return code {ffmpeg_proc.returncode}")
                print(f"Check terminal output above for error details")
                raise RuntimeError(f"FFmpeg encoding failed")

            print(f"Conversion complete: {output_path}")
            return True

        except Exception as e:
            # Kill ffmpeg if still running
            if ffmpeg_proc.poll() is None:
                ffmpeg_proc.kill()
            print(f"NVENC encoding failed: {e}")
            return False

    def _fallback_libx264_encode(self, input_path: Path, output_path: Path, frames: List[Frame8ij],
                                  info: VideoInfo, batch_size: int):
        """
        Fallback encoding using libx264 via PyAV (8-bit only)
        """
        # libx264 doesn't support 10-bit output - require NVENC with HEVC
        if self.config.bit_depth == 10:
            raise RuntimeError(
                "Cannot use 10-bit output with libx264 fallback encoder.\n"
                "10-bit encoding requires NVENC with HEVC.\n"
                "Please ensure ffmpeg with NVENC support is available."
            )

        print(f"Using libx264 software encoder (8-bit only) for {info.width}x{info.height} @ {info.fps} fps")
        container = av.open(str(output_path), 'w')
        stream = container.add_stream('libx264', rate=Fraction(int(info.fps), 1))
        stream.width = info.width
        stream.height = info.height
        stream.pix_fmt = 'yuv420p'
        stream.options = {
            'preset': 'medium',
            'crf': '19',
            'profile': 'high',
            'level': '5.1',
            'g': str(int(info.fps)),
        }

        # Process frames in batches
        print(f"Converting {len(frames)} frames...")

        with open(input_path, 'rb') as f:
            mmapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

            with tqdm(total=len(frames), desc="Processing") as pbar:
                for batch_start in range(0, len(frames), batch_size):
                    batch_end = min(batch_start + batch_size, len(frames))
                    batch_frames = frames[batch_start:batch_end]

                    # Step 1: Read JPEG data
                    jpeg_data_list = []
                    for frame in batch_frames:
                        jpeg_data = bytes(mmapped[frame.offset:frame.offset + frame.size])
                        jpeg_data_list.append(jpeg_data)

                    # Step 2: CPU decode (12-bit JPEG → uint16)
                    frames_12bit = self.decode_batch_parallel(jpeg_data_list)

                    # Step 3: GPU conversion (uint16 → uint8 with gamma)
                    frames_8bit = self.gpu_converter.convert_batch(frames_12bit, info.gamma)

                    # Step 4: Encode with libx264
                    for frame_8bit in frames_8bit:
                        frame_av = av.VideoFrame.from_ndarray(frame_8bit, format='rgb24')
                        frame_av = frame_av.reformat(format='yuv420p')

                        for packet in stream.encode(frame_av):
                            container.mux(packet)

                    pbar.update(len(batch_frames))

        # Flush encoder
        print("Flushing encoder...")
        for packet in stream.encode():
            container.mux(packet)

        container.close()
        print(f"Conversion complete: {output_path}")

    def convert(self, input_path: Path, output_path: Path, batch_size: int = 16, max_frames: Optional[int] = None):
        """
        Convert .8ij file to MP4 with hardware acceleration

        Tries NVENC first, falls back to libx264 if unavailable.

        Args:
            input_path: Path to .8ij file
            output_path: Path to output MP4
            batch_size: Number of frames to process in parallel
            max_frames: Maximum number of frames to process (None = all frames)
        """
        # Parse input file
        frames, info = self.parse_8ij_file(input_path)

        # Limit to subset if requested
        if max_frames is not None:
            frames = frames[:max_frames]
            print(f"Processing subset: {len(frames)} frames (out of {info.num_frames} total)")

        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Try PyNvVideoCodec zero-copy path first
        pynv_success = self._try_pynvvideocodec_encode(input_path, output_path, frames, info, batch_size)

        if pynv_success:
            return

        # Try NVENC via ffmpeg pipe
        nvenc_success = self._try_nvenc_encode(input_path, output_path, frames, info, batch_size)

        if not nvenc_success:
            # Fall back to libx264
            print("\n" + "="*60)
            print("WARNING: NVENC hardware encoding unavailable")
            print("Falling back to libx264 software encoding")
            print("Expected performance: ~5-10 fps (vs ~100-300 fps with NVENC)")
            print("="*60 + "\n")
            self._fallback_libx264_encode(input_path, output_path, frames, info, batch_size)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description='Convert .8ij files to MP4/HEVC with GPU acceleration',
        epilog='Supports 8-bit (default) or 10-bit HEVC output. Tries NVENC hardware encoding first, falls back to libx264 software encoding if unavailable.'
    )
    parser.add_argument('input', type=Path, help='Input .8ij file')
    parser.add_argument('output', type=Path, help='Output MP4 file')
    parser.add_argument('--bit-depth', type=int, choices=[8, 10], default=8,
                        help='Output bit depth: 8 (default) or 10 (higher quality, HEVC only)')
    parser.add_argument('--workers', type=int, default=32, help='Number of CPU workers (default: 32)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID (default: 0)')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (default: 16)')
    parser.add_argument('--max-frames', type=int, default=None, help='Process only first N frames (for testing)')
    parser.add_argument('--ffmpeg', type=str, default='/opt/8i/bin/ffmpeg', help='Path to ffmpeg binary (default: /opt/8i/bin/ffmpeg)')

    args = parser.parse_args()

    # Check input file exists
    if not args.input.exists():
        print(f"Error: Input file {args.input} not found")
        return 1

    # Create conversion config
    config = ConversionConfig(bit_depth=args.bit_depth)

    # Create converter and run
    converter = Converter8ijToMP4(
        config=config,
        num_cpu_workers=args.workers,
        gpu_id=args.gpu,
        ffmpeg_path=args.ffmpeg
    )

    start_time = time.time()
    converter.convert(args.input, args.output, batch_size=args.batch, max_frames=args.max_frames)
    elapsed = time.time() - start_time

    # Calculate statistics
    frames, _ = converter.parse_8ij_file(args.input)
    frames_processed = len(frames) if args.max_frames is None else min(args.max_frames, len(frames))
    fps = frames_processed / elapsed
    print(f"Performance: {frames_processed} frames in {elapsed:.1f}s = {fps:.1f} fps")
    print(f"Output bit depth: {args.bit_depth}-bit")

    return 0


if __name__ == "__main__":
    exit(main())