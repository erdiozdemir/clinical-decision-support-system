import sys
import asyncio
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from api.main import app, lifespan

async def test_lifespan():
    try:
        async with lifespan(app):
            print("Lifespan successfully completed!")
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_lifespan())
