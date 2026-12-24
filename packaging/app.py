"""Entry point of the packaged program: the window without arguments, else the command line."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()   # must come first: worker processes start here too
    from phadora_e.cli import main
    raise SystemExit(main(sys.argv[1:] or ["gui"]))
