"""A context manager that tracks the execution time and memory usage of the contained code."""

__all__ = ["SubprocessProfiler"]

import time

import sys
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

if "linux" in sys.platform:
    import resource  # pylint: disable=import-error


class SubprocessProfiler:
    """
    A context manager that tracks the execution time and memory usage of the subprocesses started within this context
    manager. Currently this context manager only works for Linux systems.

    Args:
        output_file_path: Path where to save the CSV file with the performance metrics.
    """

    def __init__(self, output_file_path: Union[str, Path]):
        if "linux" not in sys.platform:
            raise ValueError("SubprocessProfiler currently only supports Linux systems.")
        self._output_file_path = output_file_path
        self._start_time_wall_clock = None
        self._start_resource_usage = None

    def __enter__(self):
        self._start_resource_usage = (
            resource.getrusage(  # pylint: disable=possibly-used-before-assignment,used-before-assignment
                resource.RUSAGE_CHILDREN
            )
        )
        self._start_time_wall_clock = time.perf_counter()

    def __exit__(self, *_):
        end_wall_clock_time = time.perf_counter()
        end_resource_usage = (
            resource.getrusage(  # pylint: disable=possibly-used-before-assignment,used-before-assignment
                resource.RUSAGE_CHILDREN
            )
        )

        print("start usage", self._start_resource_usage)
        print("end usage", end_resource_usage)

        user_time = end_resource_usage.ru_utime - self._start_resource_usage.ru_utime  # User CPU time
        system_time = end_resource_usage.ru_stime - self._start_resource_usage.ru_stime  # System CPU time
        cpu_time = user_time + system_time
        maximum_rss = end_resource_usage.ru_maxrss

        wall_clock_time = end_wall_clock_time - self._start_time_wall_clock

        runtime_metrics = {
            "Wall Clock Time [s]": np.round(wall_clock_time, 2),
            "CPU Time [s]": np.round(cpu_time, 2),
            "Maximum Resident Set Size [MB]": np.round(maximum_rss / 1e3, 2),
        }

        pd.DataFrame([runtime_metrics]).to_csv(self._output_file_path, index=False)
