"""Write a new pairwise prediction directory without modifying either input."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .pipeline import match_pair
from .changes import change_index
from .review import write_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch-cache", type=Path,
                        help="Enable OASIS-Map style DINOv3 patch evidence using this cache directory")
    parser.add_argument("--patch-views", type=int, default=16,
                        help="Maximum complementary RGB views per scan when patch evidence is enabled")
    parser.add_argument("--patch-pairs", type=int, default=24,
                        help="Maximum co-visible RGB view pairs when patch evidence is enabled")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists() or args.out.is_symlink() or any(
        dest.is_relative_to(p.resolve()) for p in (args.source, args.target)
    ):
        parser.error("Choose a new output directory outside the input products")
    if args.patch_views < 2 or args.patch_pairs < 1:
        parser.error("--patch-views must be at least 2 and --patch-pairs must be positive")
    data = match_pair(args.source, args.target, patch_cache=args.patch_cache,
                      patch_views=args.patch_views, patch_pairs=args.patch_pairs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch) / "pair"
        work.mkdir()
        (work / "match.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
        (work / "changes.json").write_text(json.dumps(change_index(data), allow_nan=False, indent=2))
        (work / "joint.json").write_text(json.dumps(data["joint"], ensure_ascii=False, allow_nan=False, indent=2))
        write_review(data, work / "review.html")
        work.rename(dest)
    print(args.out, data["registration"]["status"], len(data["registration"]["anchors"]),
          {k: data[k]["assigned"] for k in ("coarse", "fine", "flat")})


if __name__ == "__main__":
    main()
