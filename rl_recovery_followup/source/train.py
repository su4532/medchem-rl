"""Compatibility import for the frozen parent trainer's numerical tests."""
import sys
import train_parent
sys.modules[__name__] = train_parent
