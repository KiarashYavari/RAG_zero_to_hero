    #               User Question
    #                     |
    #                     v
    #              Gemini LLM
    #                     |
    #            Generate 4 Queries
    #                     |
    #       +-------------+-------------+
    #       |             |             |
    #       v             v             v
    #    Query 1       Query 2       Query 3      Query 4
    #       |             |             |             |
    #       v             v             v             v
    #    ChromaDB      ChromaDB      ChromaDB      ChromaDB
    #       |             |             |             |
    #       v             v             v             v
    #     Docs 1        Docs 2        Docs 3        Docs 4
    #       |             |             |             |
    #       +-------------+-------------+-------------+
    #                     |
    #                     v
    #           Reciprocal Rank Fusion
    #                     |
    #                     v
    #            Reranked Documents
    #                     |
    #                     v
    #             RAG Prompt + Gemini
    #                     |
    #                     v
    #               Final Answer
    
"""
    Multi-Query Retrieval focuses on finding documents from multiple perspectives.

    RAG-Fusion takes those retrieved documents and ranks them according to their positions across the different result lists.

    A document that consistently appears near the top of multiple searches receives a higher score.
"""
