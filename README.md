# Bare Minimum Quick RAG Implementation

This is a bare-minimum, quick RAG implementation project. <br>
The main goal is to provide a minimalist codebase that can be easily reused for creating fast proof-of-concept (POCs) or demos.

## How to Use It?

1.  Start the Qdrant server using Docker:

    ```bash
    docker-compose up
    ```

2.  Index the data collection:

    ```bash
    uv run python index.py
    ```

3.  Query the collection using LLMs and tool calls:

    ```bash
    uv run python query.py
    ```

## Helpful Resources

*   [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
*   [Qdrant Python API Concepts](https://qdrant.tech/documentation/concepts/)
