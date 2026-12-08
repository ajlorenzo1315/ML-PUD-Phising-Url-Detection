"""Canonical report entry point; use --input and --output to choose a campaign."""
import sys
from analyze_benchmark import main
if __name__=='__main__':
    if '--input' not in sys.argv:sys.argv.extend(['--input','results/benchmark_gpu'])
    if '--output' not in sys.argv:sys.argv.extend(['--output','results/benchmark_gpu/analysis'])
    if '--kind' not in sys.argv:sys.argv.extend(['--kind','real'])
    main()
