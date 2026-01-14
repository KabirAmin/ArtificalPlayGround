#!/usr/bin/env python3
"""
Performance benchmarking script for neural network models.
Measures inference speed, memory usage, and throughput.
"""

import torch
import time
from pathlib import Path
from src.model import AdvancedCNN, LightweightCNN
import numpy as np


class ModelBenchmark:
    """Benchmark different aspects of model performance."""

    def __init__(self, model, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.results = {}

    def benchmark_inference_speed(self, input_size=(32, 3, 32, 32), num_runs=100):
        """
        Benchmark inference speed.
        
        Args:
            input_size: Shape of input tensor (batch_size, channels, height, width)
            num_runs: Number of inference runs
            
        Returns:
            dict: Timing statistics
        """
        dummy_input = torch.randn(input_size, device=self.device)

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = self.model(dummy_input)

        # Measure
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.time()
                _ = self.model(dummy_input)
                end = time.time()
                times.append((end - start) * 1000)  # Convert to ms

        times = np.array(times)

        return {
            "mean_time_ms": float(np.mean(times)),
            "std_time_ms": float(np.std(times)),
            "min_time_ms": float(np.min(times)),
            "max_time_ms": float(np.max(times)),
            "throughput_samples_per_sec": float(
                (input_size[0] * num_runs) / (np.sum(times) / 1000)
            ),
        }

    def benchmark_memory_usage(self, input_size=(32, 3, 32, 32)):
        """
        Benchmark memory usage.
        
        Returns:
            dict: Memory statistics
        """
        if self.device == "cpu":
            return {"note": "Memory benchmarking best done on GPU"}

        torch.cuda.reset_peak_memory_stats()
        dummy_input = torch.randn(input_size, device=self.device)

        with torch.no_grad():
            _ = self.model(dummy_input)

        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # Convert to MB

        return {
            "peak_memory_mb": float(peak_memory),
            "model_size_mb": sum(
                p.numel() * 4 / (1024 ** 2) for p in self.model.parameters()
            ),
        }

    def count_parameters(self):
        """Count trainable parameters."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        return {"total": int(total), "trainable": int(trainable)}

    def run_full_benchmark(self, input_size=(32, 3, 32, 32)):
        """Run complete benchmark suite."""
        print(f"Benchmarking model on {self.device.upper()}...")
        print("=" * 60)

        # Parameter count
        params = self.count_parameters()
        print(f"\nModel Parameters:")
        print(f"  Total: {params['total']:,}")
        print(f"  Trainable: {params['trainable']:,}")

        # Inference speed
        print(f"\nInference Speed (batch_size={input_size[0]}):")
        speed = self.benchmark_inference_speed(input_size)
        print(f"  Mean: {speed['mean_time_ms']:.4f} ms")
        print(f"  Std: {speed['std_time_ms']:.4f} ms")
        print(f"  Min: {speed['min_time_ms']:.4f} ms")
        print(f"  Max: {speed['max_time_ms']:.4f} ms")
        print(f"  Throughput: {speed['throughput_samples_per_sec']:.0f} samples/sec")

        # Memory usage (GPU only)
        if self.device == "cuda":
            print(f"\nMemory Usage:")
            memory = self.benchmark_memory_usage(input_size)
            if "peak_memory_mb" in memory:
                print(f"  Peak Memory: {memory['peak_memory_mb']:.2f} MB")
                print(f"  Model Size: {memory['model_size_mb']:.2f} MB")

        print("=" * 60 + "\n")

        return {"params": params, "speed": speed}


def main():
    """Main benchmark function."""
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark neural network models")
    parser.add_argument(
        "--architecture",
        type=str,
        choices=["advanced", "lightweight"],
        default="advanced",
        help="Model architecture",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for benchmarking"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to benchmark on",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=100,
        help="Number of inference runs for benchmarking",
    )

    args = parser.parse_args()

    print(f"Creating {args.architecture} model...")
    if args.architecture == "advanced":
        model = AdvancedCNN()
    else:
        model = LightweightCNN()

    benchmark = ModelBenchmark(model, device=args.device)
    benchmark.run_full_benchmark(input_size=(args.batch_size, 3, 32, 32))


if __name__ == "__main__":
    main()
