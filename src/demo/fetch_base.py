"""Download the pinned public base into this demo, then verify bundled assets."""
from assets import ensure_base, verify_assets

if __name__ == '__main__':
    print('Base:', ensure_base(download=True))
    print('Verified assets:', verify_assets())
