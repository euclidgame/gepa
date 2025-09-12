import argparse
import json
import os

from gepa.core.state import GEPAState
from gepa.core.result import GEPAResult


def main():
    parser = argparse.ArgumentParser(description="Dump initial and best candidates from a saved GEPA state")
    parser.add_argument("--run-dir", required=True, help="Path to run_dir containing gepa_state.bin")
    parser.add_argument("--initial-out", default="initial_candidate.json", help="Filename for initial candidate JSON")
    parser.add_argument("--best-out", default="best_candidate.json", help="Filename for best candidate JSON")
    args = parser.parse_args()

    run_dir = args.run_dir
    state = GEPAState.load(run_dir)
    result = GEPAResult.from_state(state)

    initial = state.program_candidates[0]
    best = result.best_candidate

    os.makedirs(run_dir, exist_ok=True)
    initial_path = os.path.join(run_dir, args.initial_out)
    best_path = os.path.join(run_dir, args.best_out)

    with open(initial_path, "w") as f:
        json.dump(initial, f, indent=2, ensure_ascii=False)
    with open(best_path, "w") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)

    print(f"Wrote initial candidate to: {initial_path}")
    print(f"Wrote best candidate to:    {best_path}")


if __name__ == "__main__":
    main()


