#!/usr/bin/env python3
"""Verify generated training data against Ora's actual schemas.

Runs structural, schema, and semantic validation on each example
in a generated batch. Valid examples go to verified/, invalid to rejected/.

Usage:
    python scripts/verify.py --batch batch_001
    python scripts/verify.py --all
    python scripts/verify.py --batch batch_001 --verbose

The script loads validation rules from config.yaml and cross-references
against Ora's actual devices.txt and tool definitions.
"""

import argparse
import json
import sys
import glob
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

try:
    import yaml
except ImportError:
    print("ERROR: 'pyyaml' package not found. Install with: pip install pyyaml")
    sys.exit(1)


SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
CONFIG_PATH = TRAINING_DIR / "config.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


@dataclass
class ValidationError:
    """A single validation error."""
    field: str
    message: str
    severity: str = "error"  # "error" or "warning"
    
    def __str__(self):
        return f"[{self.severity.upper()}] {self.field}: {self.message}"


@dataclass
class ValidationResult:
    """Result of validating a single example."""
    line_number: int
    user_input: str
    valid: bool
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    example: Dict[str, Any] = field(default_factory=dict)
    
    def __str__(self):
        status = "PASS" if self.valid else "FAIL"
        msg = f"  [{status}] Line {self.line_number}: \"{self.user_input[:60]}...\""
        if not self.valid:
            for err in self.errors:
                msg += f"\n         {err}"
        if self.warnings:
            for warn in self.warnings:
                msg += f"\n         {warn}"
        return msg


class TrainingDataVerifier:
    """Validates training examples against Ora's schemas."""
    
    def __init__(self, config: dict):
        self.config = config
        self.validation = config["validation"]
        self.valid_tools = set(self.validation["valid_tools"])
        self.valid_actions = set(self.validation["valid_actions"])
        self.valid_statuses = set(self.validation["valid_statuses"])
        self.valid_devices = set(self.validation["valid_devices"])
        self.tool_params = self.validation["tool_params"]
        self.device_properties = self.validation["device_properties"]
        
        # Build device -> valid properties lookup
        self._device_props = {}
        for category, info in self.device_properties.items():
            for device in info["devices"]:
                self._device_props[device] = {
                    "category": category,
                    "properties": info["properties"]
                }
    
    def verify_example(self, example: dict, line_num: int) -> ValidationResult:
        """Verify a single training example."""
        errors = []
        warnings = []
        
        user_input = example.get("user_input", "")
        output = example.get("expected_output", {})
        category = example.get("category", "")
        
        # === STRUCTURAL CHECKS ===
        
        if not user_input:
            errors.append(ValidationError("user_input", "Empty user input"))
        
        if not isinstance(output, dict):
            errors.append(ValidationError("expected_output", "Not a dict"))
            return ValidationResult(line_num, user_input, False, errors, warnings, example)
        
        if not output:
            errors.append(ValidationError("expected_output", "Empty output"))
            return ValidationResult(line_num, user_input, False, errors, warnings, example)
        
        # === ROUTE TO CATEGORY-SPECIFIC VALIDATION ===
        
        # Detect output type based on keys present
        has_tool = "tool" in output
        has_actions = "actions" in output
        has_say = "say" in output
        
        if has_tool or (category in ("tool_call", "tool_calls")):
            self._verify_tool_call(output, errors, warnings)
        elif has_actions or (category in ("device_command", "device_commands")):
            self._verify_device_command(output, errors, warnings)
        elif has_say or (category == "conversation"):
            self._verify_conversation(output, errors, warnings)
        elif category in ("edge_case", "edge_cases"):
            # Edge cases can be any format — validate based on what's present
            if has_tool:
                self._verify_tool_call(output, errors, warnings)
            elif has_actions:
                self._verify_device_command(output, errors, warnings)
            elif has_say:
                self._verify_conversation(output, errors, warnings)
            else:
                # Minimal check: must have status at least
                if "status" not in output:
                    errors.append(ValidationError("status", "Missing 'status' field"))
        else:
            warnings.append(ValidationError("category", f"Unknown category: {category}"))
        
        is_valid = len(errors) == 0
        return ValidationResult(line_num, user_input, is_valid, errors, warnings, example)
    
    def _verify_tool_call(self, output: dict, errors: list, warnings: list):
        """Verify a tool-call output."""
        
        # Status check
        status = output.get("status")
        if status is None:
            errors.append(ValidationError("status", "Missing 'status' field"))
            return
        
        if status not in self.valid_statuses:
            errors.append(ValidationError("status", 
                f"Invalid status '{status}'. Must be one of: {self.valid_statuses}"))
            return
        
        # Tool name check
        tool = output.get("tool")
        if status == "error":
            # Error status can have null tool
            if tool is not None and tool not in self.valid_tools:
                errors.append(ValidationError("tool",
                    f"Invalid tool name '{tool}'. Must be one of: {sorted(self.valid_tools)}"))
        elif status in ("complete", "needs_info", "needs_confirmation"):
            if tool is None:
                errors.append(ValidationError("tool", "Missing tool name"))
            elif tool not in self.valid_tools:
                errors.append(ValidationError("tool",
                    f"Invalid tool name '{tool}'. Must be one of: {sorted(self.valid_tools)}"))
        
        # Params check
        params = output.get("params", {})
        if not isinstance(params, dict):
            errors.append(ValidationError("params", "params must be a dict"))
            return
        
        # Validate required params when status is "complete"
        if status == "complete" and tool and tool in self.tool_params:
            required = self.tool_params[tool].get("required", [])
            for param in required:
                if param not in params or params[param] is None:
                    errors.append(ValidationError("params",
                        f"Tool '{tool}' with status 'complete' missing required param: '{param}'"))
        
        # Validate needs_info has question
        if status == "needs_info":
            if not output.get("question") and not output.get("missing"):
                warnings.append(ValidationError("needs_info",
                    "status 'needs_info' should have 'question' and/or 'missing' set"))
        
        # Validate needs_confirmation has options
        if status == "needs_confirmation":
            if not output.get("options"):
                warnings.append(ValidationError("needs_confirmation",
                    "status 'needs_confirmation' should have 'options' set"))
        
        # Tool-specific param validation
        if tool == "calculator" and status == "complete":
            expr = params.get("expression", "")
            if not expr or not isinstance(expr, str):
                errors.append(ValidationError("params.expression",
                    "Calculator expression must be a non-empty string"))
        
        if tool == "timer" and status == "complete":
            duration = params.get("duration")
            if not duration:
                errors.append(ValidationError("params.duration",
                    "Timer duration must be set"))
            elif not isinstance(duration, str):
                warnings.append(ValidationError("params.duration",
                    f"Timer duration should be a string, got {type(duration).__name__}"))
        
        if tool == "unit_converter" and status == "complete":
            value = params.get("value")
            if value is not None:
                try:
                    float(value)
                except (TypeError, ValueError):
                    errors.append(ValidationError("params.value",
                        f"Unit converter value must be numeric, got '{value}'"))
        
        if tool == "cancel_scheduled" and status == "complete":
            target = params.get("target_type", "")
            if target not in ("timer", "alarm"):
                errors.append(ValidationError("params.target_type",
                    f"cancel_scheduled target_type must be 'timer' or 'alarm', got '{target}'"))
    
    def _verify_device_command(self, output: dict, errors: list, warnings: list):
        """Verify a device command output."""
        
        status = output.get("status")
        if status is None:
            errors.append(ValidationError("status", "Missing 'status' field"))
            return
        
        # Cancelled is valid for devices
        valid_device_statuses = {"complete", "needs_info", "cancelled", "error"}
        if status not in valid_device_statuses:
            errors.append(ValidationError("status",
                f"Invalid status '{status}'. Must be one of: {valid_device_statuses}"))
            return
        
        if status == "cancelled":
            # Cancelled just needs empty or present actions
            return
        
        actions = output.get("actions", [])
        if not isinstance(actions, list):
            errors.append(ValidationError("actions", "actions must be a list"))
            return
        
        if status != "error" and len(actions) == 0:
            errors.append(ValidationError("actions", "actions list is empty"))
            return
        
        has_null_value = False
        for i, action in enumerate(actions):
            if not isinstance(action, dict):
                errors.append(ValidationError(f"actions[{i}]", "action must be a dict"))
                continue
            
            device = action.get("device")
            prop = action.get("property")
            value = action.get("value")
            
            # Device validation
            # Allow null device when status is needs_info and missing points to device
            if not device:
                if status != "needs_info":
                    errors.append(ValidationError(f"actions[{i}].device", "Missing device"))
            elif device != "all_lights" and device not in self.valid_devices:
                errors.append(ValidationError(f"actions[{i}].device",
                    f"Unknown device '{device}'. Valid: {sorted(self.valid_devices)}"))
            
            # Property validation (if we know the device)
            if device and device in self._device_props and prop:
                valid_props = self._device_props[device]["properties"]
                if prop not in valid_props:
                    errors.append(ValidationError(f"actions[{i}].property",
                        f"Invalid property '{prop}' for device '{device}'. "
                        f"Valid: {list(valid_props.keys())}"))
                
                # Value range validation (when value is not null)
                if value is not None and prop in valid_props:
                    prop_def = valid_props[prop]
                    if isinstance(prop_def, list):
                        # Enum values (on/off, lock/unlock, etc.)
                        value_str = str(value).lower()
                        if value_str not in [str(v).lower() for v in prop_def]:
                            errors.append(ValidationError(f"actions[{i}].value",
                                f"Invalid value '{value}' for {device}.{prop}. "
                                f"Valid: {prop_def}"))
                    elif isinstance(prop_def, dict) and "min" in prop_def:
                        # Numeric range
                        try:
                            num_val = float(value)
                            if num_val < prop_def["min"] or num_val > prop_def["max"]:
                                errors.append(ValidationError(f"actions[{i}].value",
                                    f"Value {value} out of range for {device}.{prop}. "
                                    f"Valid: {prop_def['min']}-{prop_def['max']}"))
                        except (TypeError, ValueError):
                            pass  # Non-numeric value for numeric prop — might be OK
            
            if value is None:
                has_null_value = True
        
        # Consistency: if any value is null, status should be needs_info or error
        if has_null_value and status == "complete":
            errors.append(ValidationError("status",
                "Status is 'complete' but some action values are null — should be 'needs_info' or 'error'"))
        
        # Consistency: needs_info should have question
        if status == "needs_info":
            if not output.get("question"):
                warnings.append(ValidationError("question",
                    "status 'needs_info' should have 'question' set"))
            if not output.get("missing"):
                warnings.append(ValidationError("missing",
                    "status 'needs_info' should have 'missing' set (e.g., 'actions[0].value')"))
    
    def _verify_conversation(self, output: dict, errors: list, warnings: list):
        """Verify a conversation output."""
        
        if "say" not in output:
            errors.append(ValidationError("say", "Missing 'say' field"))
        elif not isinstance(output["say"], str):
            errors.append(ValidationError("say", "say must be a string"))
        
        if "continue_conversation" not in output:
            errors.append(ValidationError("continue_conversation",
                "Missing 'continue_conversation' field"))
        elif not isinstance(output["continue_conversation"], bool):
            errors.append(ValidationError("continue_conversation",
                "continue_conversation must be a boolean"))
        
        if "cancelled" not in output:
            errors.append(ValidationError("cancelled", "Missing 'cancelled' field"))
        elif not isinstance(output["cancelled"], bool):
            errors.append(ValidationError("cancelled", "cancelled must be a boolean"))
        
        # question should be string or null
        question = output.get("question")
        if question is not None and not isinstance(question, str):
            errors.append(ValidationError("question", "question must be a string or null"))
        
        # Consistency: cancelled=true should have empty or minimal say
        if output.get("cancelled") and output.get("say") and len(output["say"]) > 50:
            warnings.append(ValidationError("say",
                "cancelled=true but 'say' is long — cancelled responses should be minimal"))
        
        # Consistency: continue_conversation=true and cancelled=true doesn't make sense
        if output.get("continue_conversation") and output.get("cancelled"):
            errors.append(ValidationError("flags",
                "continue_conversation=true AND cancelled=true is contradictory"))


def load_batch(batch_name: str) -> Tuple[List[dict], Path]:
    """Load a batch file from generated/ directory."""
    # Handle with or without .jsonl extension
    if not batch_name.endswith(".jsonl"):
        batch_name = batch_name + ".jsonl"
    
    batch_path = TRAINING_DIR / "generated" / batch_name
    if not batch_path.exists():
        print(f"ERROR: Batch file not found: {batch_path}")
        sys.exit(1)
    
    examples = []
    with open(batch_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError as e:
                    examples.append({"_parse_error": str(e), "_raw": line})
    
    return examples, batch_path


def save_results(results: List[ValidationResult], batch_name: str):
    """Save valid examples to verified/, invalid to rejected/."""
    verified_dir = TRAINING_DIR / "verified"
    rejected_dir = TRAINING_DIR / "rejected"
    verified_dir.mkdir(exist_ok=True)
    rejected_dir.mkdir(exist_ok=True)
    
    base_name = batch_name.replace(".jsonl", "")
    
    valid_examples = [r.example for r in results if r.valid]
    invalid_examples = []
    for r in results:
        if not r.valid:
            entry = dict(r.example)
            entry["_validation_errors"] = [str(e) for e in r.errors]
            entry["_line_number"] = r.line_number
            invalid_examples.append(entry)
    
    # Save verified
    if valid_examples:
        verified_file = verified_dir / f"{base_name}.jsonl"
        with open(verified_file, "w") as f:
            for ex in valid_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"\n  Verified: {verified_file.name} ({len(valid_examples)} examples)")
    
    # Save rejected
    if invalid_examples:
        rejected_file = rejected_dir / f"{base_name}_rejected.jsonl"
        with open(rejected_file, "w") as f:
            for ex in invalid_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"  Rejected: {rejected_file.name} ({len(invalid_examples)} examples)")


def main():
    parser = argparse.ArgumentParser(description="Verify generated training data")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--batch", help="Verify a specific batch (e.g., batch_001)")
    group.add_argument("--all", action="store_true", help="Verify all unverified batches")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show all results")
    
    args = parser.parse_args()
    
    config = load_config()
    verifier = TrainingDataVerifier(config)
    
    # Collect batches to verify
    if args.all:
        batch_files = sorted(glob.glob(
            str(TRAINING_DIR / "generated" / "batch_*.jsonl")))
        if not batch_files:
            print("No batch files found in generated/")
            return
        batch_names = [Path(f).stem for f in batch_files]
    else:
        batch_names = [args.batch]
    
    total_valid = 0
    total_invalid = 0
    total_warnings = 0
    
    for batch_name in batch_names:
        print(f"\n{'='*60}")
        print(f"Verifying: {batch_name}")
        print(f"{'='*60}")
        
        examples, batch_path = load_batch(batch_name)
        
        if not examples:
            print(f"  No examples found in {batch_name}")
            continue
        
        results = []
        for i, example in enumerate(examples, 1):
            # Handle parse errors
            if "_parse_error" in example:
                result = ValidationResult(
                    line_number=i,
                    user_input="[JSON PARSE ERROR]",
                    valid=False,
                    errors=[ValidationError("json", f"Parse error: {example['_parse_error']}")],
                    example=example,
                )
            else:
                result = verifier.verify_example(example, i)
            
            results.append(result)
            
            if args.verbose or not result.valid:
                print(result)
        
        # Summary
        valid = sum(1 for r in results if r.valid)
        invalid = sum(1 for r in results if not r.valid)
        warns = sum(len(r.warnings) for r in results)
        
        total_valid += valid
        total_invalid += invalid
        total_warnings += warns
        
        print(f"\n  Summary: {valid}/{len(results)} passed, {invalid} rejected, {warns} warnings")
        
        # Error breakdown
        if invalid > 0:
            error_types = {}
            for r in results:
                for err in r.errors:
                    key = err.field
                    error_types[key] = error_types.get(key, 0) + 1
            print(f"  Error breakdown:")
            for field, count in sorted(error_types.items(), key=lambda x: -x[1]):
                print(f"    {field}: {count}")
        
        # Save results
        save_results(results, batch_name + ".jsonl")
    
    # Grand total
    if len(batch_names) > 1:
        print(f"\n{'='*60}")
        print(f"TOTAL: {total_valid} valid, {total_invalid} rejected, {total_warnings} warnings")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
