import sys

from sim import guards

sys.dont_write_bytecode = True
guards.install_write_guard()
