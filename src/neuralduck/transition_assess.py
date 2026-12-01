"""Score saved sequence traces against the protocol without changing criteria."""
import json
from .demo import ROOT


def first_sustained(rows, predicate):
    for i, row in enumerate(rows):
        if all(predicate(later) for later in rows[i:]):
            return row.get("segment_elapsed_seconds", row["time"] - rows[0]["time"])
    return None


def main():
    out = ROOT / (ROOT / "artifacts/transition-sequence-current.txt").read_text().strip()
    protocol = json.loads((out / "protocol.json").read_text())
    criteria = protocol["criteria"]
    all_results = []
    for repetition in range(1, protocol["repetitions"] + 1):
        trace = json.loads((out / f"trace-{repetition}.json").read_text())
        events = json.loads((out / f"events-{repetition}.json").read_text())
        by_name = {name: [r for r in trace if r["segment"] == name]
                   for name, *_ in protocol["segments"]}
        checks = {}
        for name, threshold, key in [
            ("forward", criteria["forward_body_vx_min_mps"], "mean_tail_vx"),
            ("forward_after_resume", criteria["forward_body_vx_min_mps"], "mean_tail_vx"),
            ("backward", criteria["backward_body_vx_max_mps"], "mean_tail_vx"),
            ("left", criteria["left_yaw_min_radps"], "mean_tail_yaw"),
            ("right", criteria["right_yaw_max_radps"], "mean_tail_yaw"),
        ]:
            rows = by_name[name]
            measured = [r["measured_vx" if key.endswith("vx") else "measured_yaw"] for r in rows[len(rows)//2:]]
            mean = sum(measured) / len(measured)
            checks[name + "_direction"] = mean >= threshold if threshold > 0 else mean <= threshold
        for name, mode, intention, seconds in protocol["segments"]:
            if mode not in ("turn", "forward_backward") or intention == 0 or name.startswith("attempt"):
                continue
            rows = by_name[name]
            axis = "vx" if mode == "forward_backward" else "yaw"
            sign = 1 if intention == 1 else -1
            threshold = .03 if axis == "vx" else .2
            tail = rows[len(rows)//2:]
            checks[name + "_direction"] = sign * sum(r["measured_" + axis] for r in tail)/len(tail) >= threshold
            delay = next((r["segment_elapsed_seconds"] for r in rows if sign*r["applied_"+axis] > 0), None)
            checks[name + "_timely_command"] = delay is not None and delay <= .5
        for event in events:
            if event["segment"] in ("left", "forward_switch", "right", "backward_switch"):
                checks[event["segment"] + "_switch_clears_pending"] = event["pending_cleared"] and event["window_count"] == 0 and event["gate"]["count"] == 0
        checks["turn_attempt_latched_ignored"] = all(r["intention"] == 0 and r["applied_vx"] == r["applied_yaw"] == 0 for r in by_name["attempt_turn_emergency"])
        stop_details = {}
        for name in ["rest_after_forward", "rest_after_backward"]:
            rows = by_name[name]
            command_delay = first_sustained(rows, lambda r: r["applied_vx"] == r["applied_yaw"] == 0)
            physical_delay = first_sustained(rows, lambda r: abs(r["measured_vx"]) <= .02 and abs(r["measured_yaw"]) <= .1)
            stop_details[name] = dict(command_delay_seconds=command_delay, physical_delay_seconds=physical_delay)
            checks[name + "_command_stop"] = command_delay is not None and command_delay <= criteria["command_stop_deadline_seconds"]
            checks[name + "_physical_stop"] = physical_delay is not None and physical_delay <= criteria["physical_stop_deadline_seconds"]
        checks["no_falls"] = not any(r["fall"] for r in trace)
        checks["emergency_latched_zero"] = all(not r["emergency"] or r["applied_vx"] == r["applied_yaw"] == 0 for r in trace)
        checks["attempt_during_emergency_ignored"] = all(r["intention"] == 0 and r["applied_vx"] == r["applied_yaw"] == 0 for r in by_name["attempt_during_emergency"])
        reset = next(e["reset_state"] for e in events if e["segment"] == "reset")
        checks["reset_cleared_all"] = all([reset["command_cleared"], reset["intent_rest"], reset["policy_action_norm"] == 0, reset["window_count"] == 0, reset["emergency_cleared"], reset["circuit_zero"], reset["reset_request_cleared"], reset["task"] == "turn", all(reset["gate_empty"][k] == 0 for k in ("candidate", "count", "direction"))])
        checks["final_rest"] = all(r["applied_vx"] == r["applied_yaw"] == 0 for r in by_name["final_rest"])
        all_results.append(dict(repetition=repetition, pass_all=all(checks.values()), checks=checks, stops=stop_details))
    (out / "assessment.json").write_text(json.dumps(all_results, indent=2))
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
