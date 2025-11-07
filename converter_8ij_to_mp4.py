#!/usr/bin/env python3
"""
8ij to MP4 Converter with GPU Acceleration
Converts 12-bit JPEG sequences (.8ij) to H.264 MP4 using NVENC

Pipeline:
1. CPU: Decode 12-bit JPEG → uint16 (0-4095)
2. GPU: Normalize to float32 (0-1) → Gamma correction → Convert to uint8 (0-255)
3. GPU: Encode to H.264 using NVENC
"""

import struct
import mmap
import queue
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional
from dataclasses import dataclass
from fractions import Fraction
import json
import time

import numpy as np
import cupy as cp
import av
from tqdm import tqdm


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


class GPU12to8Converter:
    """
    GPU converter for 12-bit to 8-bit with proper normalization and gamma correction
    Following the exact C++ pipeline from the source code
    """

    def __init__(self, gpu_id: int = 0):
        """Initialize GPU converter"""
        cp.cuda.Device(gpu_id).use()
        self.gpu_id = gpu_id

        # Compile CUDA kernel for conversion
        self._compile_kernels()

    def _compile_kernels(self):
        """Compile optimized CUDA kernels"""

        # Kernel matching the C++ conversion pipeline
        self.conversion_kernel = cp.RawKernel(r'''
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

    def convert_batch(self, frames_12bit: List[np.ndarray], gamma: float = 2.2) -> List[np.ndarray]:
        """
        Convert batch of 12-bit frames to 8-bit with gamma correction

        Args:
            frames_12bit: List of numpy arrays with uint16 values (0-4095)
            gamma: Gamma correction value (default 2.2 for 12-bit)

        Returns:
            List of uint8 arrays (0-255)
        """
        frames_8bit = []

        for frame_12bit in frames_12bit:
            height, width, channels = frame_12bit.shape
            num_pixels = height * width * channels

            # Transfer to GPU
            gpu_frame_12bit = cp.asarray(frame_12bit.ravel(), dtype=cp.uint16)
            gpu_frame_8bit = cp.empty(num_pixels, dtype=cp.uint8)

            # Launch kernel
            threads_per_block = 256
            blocks = (num_pixels + threads_per_block - 1) // threads_per_block

            self.conversion_kernel(
                (blocks,), (threads_per_block,),
                (gpu_frame_12bit, gpu_frame_8bit, num_pixels, gamma)
            )

            # Reshape and transfer back
            frame_8bit = cp.asnumpy(gpu_frame_8bit).reshape((height, width, channels))
            frames_8bit.append(frame_8bit)

        return frames_8bit


class Converter8ijToMP4:
    """Main converter class for .8ij to MP4"""

    def __init__(self, num_cpu_workers: int = 16, gpu_id: int = 0):
        """
        Initialize converter

        Args:
            num_cpu_workers: Number of CPU threads for parallel JPEG decode
            gpu_id: GPU device ID
        """
        self.num_cpu_workers = num_cpu_workers
        self.gpu_converter = GPU12to8Converter(gpu_id)
        self.gpu_id = gpu_id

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
                            gamma=2.2 if bpp == 12 else 1.0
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
                    gamma=2.2
                )
        else:
            # Default values
            info = VideoInfo(
                width=2048,
                height=1498,
                bpp=12,
                num_frames=len(frames),
                fps=30.0,
                gamma=2.2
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

    def convert(self, input_path: Path, output_path: Path, batch_size: int = 16, max_frames: Optional[int] = None):
        """
        Convert .8ij file to MP4 with hardware acceleration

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

        # Setup H.264 encoder (use libx264 software encoder)
        # Note: NVENC hardware encoding not available on this system
        print(f"Initializing libx264 encoder for {info.width}x{info.height} @ {info.fps} fps")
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

                    # Step 1: Read JPEG data from memory-mapped file
                    jpeg_data_list = []
                    for frame in batch_frames:
                        jpeg_data = bytes(mmapped[frame.offset:frame.offset + frame.size])
                        jpeg_data_list.append(jpeg_data)

                    # Step 2: CPU parallel decode (12-bit JPEG → uint16)
                    frames_12bit = self.decode_batch_parallel(jpeg_data_list)

                    # Step 3: GPU conversion (uint16 → normalize → gamma → uint8)
                    frames_8bit = self.gpu_converter.convert_batch(frames_12bit, info.gamma)

                    # Step 4: Encode with NVENC
                    for frame_8bit in frames_8bit:
                        # Convert RGB to YUV420p for encoder
                        frame_av = av.VideoFrame.from_ndarray(frame_8bit, format='rgb24')
                        frame_av = frame_av.reformat(format='yuv420p')

                        # Encode frame
                        for packet in stream.encode(frame_av):
                            container.mux(packet)

                    pbar.update(len(batch_frames))

        # Flush encoder
        print("Flushing encoder...")
        for packet in stream.encode():
            container.mux(packet)

        container.close()
        print(f"Conversion complete: {output_path}")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Convert .8ij files to MP4 with GPU acceleration')
    parser.add_argument('input', type=Path, help='Input .8ij file')
    parser.add_argument('output', type=Path, help='Output MP4 file')
    parser.add_argument('--workers', type=int, default=16, help='Number of CPU workers (default: 16)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID (default: 0)')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (default: 16)')
    parser.add_argument('--max-frames', type=int, default=None, help='Process only first N frames (for testing)')

    args = parser.parse_args()

    # Check input file exists
    if not args.input.exists():
        print(f"Error: Input file {args.input} not found")
        return 1

    # Create converter and run
    converter = Converter8ijToMP4(num_cpu_workers=args.workers, gpu_id=args.gpu)

    start_time = time.time()
    converter.convert(args.input, args.output, batch_size=args.batch, max_frames=args.max_frames)
    elapsed = time.time() - start_time

    # Calculate statistics
    frames, _ = converter.parse_8ij_file(args.input)
    frames_processed = len(frames) if args.max_frames is None else min(args.max_frames, len(frames))
    fps = frames_processed / elapsed
    print(f"Performance: {frames_processed} frames in {elapsed:.1f}s = {fps:.1f} fps")

    return 0


if __name__ == "__main__":
    exit(main())