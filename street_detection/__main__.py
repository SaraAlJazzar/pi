"""Default: run full Darb live loop (API-only flags via run_darb.sh or DARB_GEMINI_ONLY)."""
from .darb_live import main

if __name__ == "__main__":
    main()
