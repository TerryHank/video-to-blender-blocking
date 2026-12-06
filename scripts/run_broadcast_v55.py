"""Reconstruct an original basketball clip with stabilized YOLO person positions."""
from run_broadcast_v54 import main


if __name__ == '__main__':
    main(version='5.5', position_assisted=True)
