#!/usr/bin/env python3
"""
Test and validation script for 8ij to MP4 converter
Compares output with original tool and provides performance metrics
"""

import subprocess
import time
import os
from pathlib import Path
import numpy as np
import cv2
import json
from typing import Optional
import psutil
import py3nvml.py3nvml as nvml

from converter_8ij_to_mp4 import Converter8ijToMP4, VideoInfo


class ConverterValidator:
    """Validation and benchmarking for the converter"""

    def __init__(self, gpu_id: int = 0):
        self.gpu_id = gpu_id
        # Initialize NVML for GPU monitoring
        try:
            nvml.nvmlInit()
            self.gpu_handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
            self.has_nvml = True
        except:
            self.has_nvml = False
            print("Warning: NVML not available, GPU monitoring disabled")

    def monitor_gpu(self):
        """Get current GPU utilization and memory usage"""
        if not self.has_nvml:
            return None, None

        try:
            util = nvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
            mem = nvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
            return util.gpu, mem.used // (1024 * 1024)  # MB
        except:
            return None, None

    def benchmark_original_tool(self, input_path: Path, output_path: Path) -> dict:
        """
        Benchmark the original C++ tool

        Args:
            input_path: Path to .8ij file
            output_path: Path to output MP4

        Returns:
            Dictionary with performance metrics
        """
        print("\n=== Benchmarking Original Tool ===")

        # Find the original tool
        tool_path = Path("/home/eighti/Recorder_redist/bin/8i_formats_app")
        if not tool_path.exists():
            print(f"Original tool not found at {tool_path}")
            return {}

        # Run original tool
        cmd = [
            str(tool_path),
            "gen_avi",
            str(input_path),
            str(output_path),
            "-w", "2048"  # Width parameter
        ]

        start_time = time.time()
        start_cpu = psutil.cpu_percent(interval=0.1)

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # Monitor while running
            max_gpu_util = 0
            max_gpu_mem = 0

            while process.poll() is None:
                gpu_util, gpu_mem = self.monitor_gpu()
                if gpu_util:
                    max_gpu_util = max(max_gpu_util, gpu_util)
                if gpu_mem:
                    max_gpu_mem = max(max_gpu_mem, gpu_mem)
                time.sleep(0.1)

            stdout, stderr = process.communicate()

            elapsed = time.time() - start_time
            avg_cpu = psutil.cpu_percent(interval=0.1)

            if process.returncode != 0:
                print(f"Original tool failed: {stderr}")
                return {}

            # Count frames from output
            if output_path.exists():
                cap = cv2.VideoCapture(str(output_path))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
            else:
                frame_count = 0

            fps = frame_count / elapsed if elapsed > 0 else 0

            results = {
                'elapsed_time': elapsed,
                'frame_count': frame_count,
                'fps': fps,
                'avg_cpu': avg_cpu,
                'max_gpu_util': max_gpu_util,
                'max_gpu_mem_mb': max_gpu_mem
            }

            print(f"Original tool results:")
            print(f"  Time: {elapsed:.1f}s")
            print(f"  FPS: {fps:.1f}")
            print(f"  CPU: {avg_cpu:.1f}%")
            print(f"  GPU: {max_gpu_util}% util, {max_gpu_mem}MB mem")

            return results

        except Exception as e:
            print(f"Error running original tool: {e}")
            return {}

    def benchmark_new_converter(self, input_path: Path, output_path: Path,
                                num_workers: int = 16) -> dict:
        """
        Benchmark the new Python converter

        Args:
            input_path: Path to .8ij file
            output_path: Path to output MP4
            num_workers: Number of CPU workers

        Returns:
            Dictionary with performance metrics
        """
        print("\n=== Benchmarking New Converter ===")

        converter = Converter8ijToMP4(num_cpu_workers=num_workers, gpu_id=self.gpu_id)

        start_time = time.time()
        start_cpu = psutil.cpu_percent(interval=0.1)

        # Monitor GPU during conversion
        max_gpu_util = 0
        max_gpu_mem = 0

        def monitor():
            nonlocal max_gpu_util, max_gpu_mem
            while not done:
                gpu_util, gpu_mem = self.monitor_gpu()
                if gpu_util:
                    max_gpu_util = max(max_gpu_util, gpu_util)
                if gpu_mem:
                    max_gpu_mem = max(max_gpu_mem, gpu_mem)
                time.sleep(0.1)

        done = False
        import threading
        monitor_thread = threading.Thread(target=monitor)
        monitor_thread.start()

        try:
            converter.convert(input_path, output_path)
            done = True
            monitor_thread.join()

            elapsed = time.time() - start_time
            avg_cpu = psutil.cpu_percent(interval=0.1)

            # Count frames
            frames, _ = converter.parse_8ij_file(input_path)
            frame_count = len(frames)
            fps = frame_count / elapsed if elapsed > 0 else 0

            results = {
                'elapsed_time': elapsed,
                'frame_count': frame_count,
                'fps': fps,
                'avg_cpu': avg_cpu,
                'max_gpu_util': max_gpu_util,
                'max_gpu_mem_mb': max_gpu_mem
            }

            print(f"New converter results:")
            print(f"  Time: {elapsed:.1f}s")
            print(f"  FPS: {fps:.1f}")
            print(f"  CPU: {avg_cpu:.1f}%")
            print(f"  GPU: {max_gpu_util}% util, {max_gpu_mem}MB mem")

            return results

        except Exception as e:
            print(f"Error running new converter: {e}")
            done = True
            monitor_thread.join()
            return {}

    def compare_outputs(self, output1: Path, output2: Path) -> dict:
        """
        Compare two video outputs for quality validation

        Args:
            output1: First video file
            output2: Second video file

        Returns:
            Dictionary with comparison metrics
        """
        print("\n=== Comparing Outputs ===")

        if not output1.exists() or not output2.exists():
            print("One or both output files don't exist")
            return {}

        cap1 = cv2.VideoCapture(str(output1))
        cap2 = cv2.VideoCapture(str(output2))

        frame_count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Frame counts: {frame_count1} vs {frame_count2}")

        # Compare first few frames
        max_diff = 0
        avg_diff = 0
        frames_compared = 0

        for i in range(min(10, frame_count1, frame_count2)):
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()

            if not ret1 or not ret2:
                break

            # Convert to same format
            if frame1.shape != frame2.shape:
                frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

            # Calculate difference
            diff = cv2.absdiff(frame1, frame2)
            max_diff = max(max_diff, diff.max())
            avg_diff += diff.mean()
            frames_compared += 1

        cap1.release()
        cap2.release()

        if frames_compared > 0:
            avg_diff /= frames_compared

        results = {
            'frame_count_diff': abs(frame_count1 - frame_count2),
            'max_pixel_diff': max_diff,
            'avg_pixel_diff': avg_diff,
            'frames_compared': frames_compared
        }

        print(f"Comparison results:")
        print(f"  Frame count difference: {results['frame_count_diff']}")
        print(f"  Max pixel difference: {max_diff}")
        print(f"  Avg pixel difference: {avg_diff:.2f}")

        return results

    def run_full_test(self, input_path: Path, num_workers: int = 16):
        """
        Run full validation test

        Args:
            input_path: Path to .8ij file
            num_workers: Number of CPU workers for new converter
        """
        print(f"\n{'='*60}")
        print(f"Testing converter with: {input_path}")
        print(f"{'='*60}")

        # Create temp directory for outputs
        test_dir = Path("/tmp/8ij_converter_test")
        test_dir.mkdir(exist_ok=True)

        output_original = test_dir / "output_original.mp4"
        output_new = test_dir / "output_new.mp4"

        # Benchmark original tool
        original_results = self.benchmark_original_tool(input_path, output_original)

        # Benchmark new converter
        new_results = self.benchmark_new_converter(input_path, output_new, num_workers)

        # Compare outputs
        comparison = self.compare_outputs(output_original, output_new)

        # Print summary
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")

        if original_results and new_results:
            speedup = original_results['elapsed_time'] / new_results['elapsed_time']
            print(f"Speedup: {speedup:.1f}x")
            print(f"Original: {original_results['fps']:.1f} fps")
            print(f"New:      {new_results['fps']:.1f} fps")

            if comparison:
                if comparison['avg_pixel_diff'] < 5:
                    print("✓ Output quality validated (minimal difference)")
                else:
                    print("⚠ Output quality differs significantly")

        return {
            'original': original_results,
            'new': new_results,
            'comparison': comparison
        }


def main():
    """Main test entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Test and validate 8ij to MP4 converter')
    parser.add_argument('input', type=Path, help='Input .8ij file to test')
    parser.add_argument('--workers', type=int, default=16, help='Number of CPU workers')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file {args.input} not found")
        return 1

    validator = ConverterValidator(gpu_id=args.gpu)
    results = validator.run_full_test(args.input, num_workers=args.workers)

    # Save results
    results_file = Path("test_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_file}")

    return 0


if __name__ == "__main__":
    exit(main())