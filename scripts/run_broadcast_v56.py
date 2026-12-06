"""Reconstruct an original basketball clip with SAM 2.1 instance segmentation."""
from run_broadcast_v54 import main


if __name__ == '__main__':
    main(version='5.6', position_assisted=True, sam21=True)
