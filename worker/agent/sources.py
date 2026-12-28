import random


class SimulatedSource:
    """Healthy GPUs with plausible readings, for machines without real ones."""

    name = "simulated"

    def __init__(self, node_id: str, gpu_count: int):
        self.node_id = node_id
        self.temperatures = [random.uniform(36, 44) for _ in range(gpu_count)]

    def read_gpus(self) -> list[dict]:
        self.temperatures = [
            min(48.0, max(32.0, temperature + random.uniform(-1.5, 1.5)))
            for temperature in self.temperatures
        ]
        return [
            {
                "id": f"SIM-{self.node_id}-{index}",
                "index": index,
                "model": "Simulated GPU",
                "memory_mb": 24576,
                "metrics": {
                    "temperature_c": round(temperature, 1),
                    "utilization_percent": 0,
                    "corrected_memory_errors": 0,
                },
            }
            for index, temperature in enumerate(self.temperatures)
        ]
