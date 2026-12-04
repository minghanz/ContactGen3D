"""
Utility functions for loading and working with multi-step guidance schedules.
"""

import yaml
import os
from typing import Dict, Optional, Union

def load_schedule_from_yaml(file_path: str, schedule_name: str) -> Dict:
    """Load a specific schedule from a YAML configuration file.
    
    Args:
        file_path: Path to the YAML file
        schedule_name: Name of the schedule to load
        
    Returns:
        Dictionary containing the schedule configuration
        
    Raises:
        FileNotFoundError: If the YAML file doesn't exist
        KeyError: If the schedule name is not found in the file
        yaml.YAMLError: If the YAML file is malformed
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Schedule file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        config = yaml.safe_load(f)
    
    if schedule_name not in config:
        available_schedules = list(config.keys())
        raise KeyError(f"Schedule '{schedule_name}' not found. Available schedules: {available_schedules}")
    
    schedule_config = config[schedule_name]
    if 'schedule' not in schedule_config:
        raise KeyError(f"Schedule '{schedule_name}' missing 'schedule' key")
    
    return schedule_config['schedule']

def list_available_schedules(file_path: str) -> Dict[str, str]:
    """List all available schedules in a YAML file with their descriptions.
    
    Args:
        file_path: Path to the YAML file
        
    Returns:
        Dictionary mapping schedule names to their descriptions
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Schedule file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        config = yaml.safe_load(f)
    
    schedules = {}
    for name, schedule_config in config.items():
        description = schedule_config.get('description', 'No description available')
        schedules[name] = description
    
    return schedules

def validate_schedule(schedule: Dict) -> bool:
    """Validate a multi-step guidance schedule.
    
    Args:
        schedule: Schedule dictionary to validate
        
    Returns:
        True if valid, raises ValueError if invalid
    """
    if not isinstance(schedule, dict):
        raise ValueError("Schedule must be a dictionary")
    
    valid_keys = {'multi_gradient_iterations', 'recurrent_iterations', 'guidance_strength_multiplier'}
    
    for step_key, step_config in schedule.items():
        # Validate step key format
        if not (step_key.startswith('step_') or step_key.startswith('t_')):
            raise ValueError(f"Invalid step key format: {step_key}. Must start with 'step_' or 't_'")
        
        # Validate step config
        if not isinstance(step_config, dict):
            raise ValueError(f"Step config for {step_key} must be a dictionary")
        
        # Check for unknown keys
        unknown_keys = set(step_config.keys()) - valid_keys
        if unknown_keys:
            raise ValueError(f"Unknown keys in {step_key}: {unknown_keys}")
        
        # Validate value ranges
        if 'multi_gradient_iterations' in step_config:
            val = step_config['multi_gradient_iterations']
            if not isinstance(val, int) or val < 1:
                raise ValueError(f"multi_gradient_iterations must be integer >= 1 in {step_key}")
        
        if 'recurrent_iterations' in step_config:
            val = step_config['recurrent_iterations']  
            if not isinstance(val, int) or val < 1:
                raise ValueError(f"recurrent_iterations must be integer >= 1 in {step_key}")
        
        if 'guidance_strength_multiplier' in step_config:
            val = step_config['guidance_strength_multiplier']
            if not isinstance(val, (int, float)) or val < 0:
                raise ValueError(f"guidance_strength_multiplier must be number >= 0 in {step_key}")
    
    return True

# Example usage
if __name__ == "__main__":
    # List available schedules
    config_file = "config/multi_step_guidance_schedules_simple.yaml"
    
    try:
        schedules = list_available_schedules(config_file)
        print("Available schedules:")
        for name, desc in schedules.items():
            print(f"  {name}: {desc}")
        
        # Load and validate a specific schedule
        schedule = load_schedule_from_yaml(config_file, "progressive_simple")
        validate_schedule(schedule)
        print(f"\nLoaded schedule: {schedule}")
        
    except Exception as e:
        print(f"Error: {e}")
