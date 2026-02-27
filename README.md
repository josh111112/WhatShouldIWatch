# WhatShouldIWatch

The users watch list needs to be public for this to work.

Embeddings work best with natural language so we need to squish the json data into a natural language format so the RAG can work with it. 


The path that needs to happen:

1. first we get the users watchlist

2. then we go through each movie and find the movie ID through the TMBD api

3. then we get the movie details through the TMBD api using the ID

4. we then turn the json data into a natural language format

5. we then create embeddings for each movie

6. we then create a vector store with the embeddings

7. we then create a RAG with the vector store

8. we then create a chatbot with the RAG
