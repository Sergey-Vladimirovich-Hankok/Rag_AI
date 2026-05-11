from src.vectorstore import VectorStore


async def test_store():
    store = VectorStore()
    count = await store.count()
    print(f"Documents in store: {count}")
    assert isinstance(count, int)
    print("PASS: store count")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_store())
