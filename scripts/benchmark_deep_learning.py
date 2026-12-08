"""Use the unified runner with optional character models D00–D02."""
import sys
from benchmark_ml import main
if __name__=='__main__':
    if '--models' not in sys.argv: sys.argv.extend(['--models','D00','D01','D02'])
    main()
