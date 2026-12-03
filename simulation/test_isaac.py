import isaacsim
from omni.isaac.kit import SimulationApp

simulation_app = SimulationApp({"headless": True})

from omni.isaac.core import World

world = World()
world.scene.add_default_ground_plane()

print("=" * 40)
print("Isaac Sim 연결 성공!")
print("=" * 40)

simulation_app.close()
