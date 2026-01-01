import os
from typing import List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from path import PUBLICATION_PATH
from util import load_json, group_docs_by_id
from vectordb import VectorDB
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)
# Load environment variables
load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_documents() -> List[str]:
    """
    Load documents for demonstration.

    Returns:
        List of sample documents
    """
    results = []
    # TODO: Implement document loading
    # HINT: Read the documents from the data directory
    # HINT: Return a list of documents
    # HINT: Your implementation depends on the type of documents you are using (.txt, .pdf, etc.)

    # Your implementation here
    publications = load_json(PUBLICATION_PATH)
    grouped_docs = group_docs_by_id(publications)

    pub_id = os.getenv("PUBLICATION_ID")

    if not pub_id:
        raise ValueError("PUBLICATION_ID not set")

    if pub_id not in grouped_docs:
        raise ValueError(f"Publication {pub_id} not found")

    results = grouped_docs[pub_id]
    logger.debug(results)
    return results


class RAGAssistant:
    """
    A simple RAG-based AI assistant using ChromaDB and multiple LLM providers.
    Supports OpenAI, Groq, and Google Gemini APIs.
    """

    def __init__(self):
        """Initialize the RAG assistant."""
        # Initialize LLM - check for available API keys in order of preference
        self.llm = self._initialize_llm()
        if not self.llm:
            raise ValueError(
                "No valid API key found. Please set one of: "
                "OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )

        # Initialize vector database
        self.vector_db = VectorDB()

        # Create RAG prompt template
        # TODO: Implement your RAG prompt template
        # HINT: Use ChatPromptTemplate.from_template() with a template string
        # HINT: Your template should include placeholders for {context} and {question}
        # HINT: Design your prompt to effectively use retrieved context to answer questions
        RAG_PROMPT = ChatPromptTemplate.from_template("""
        You are a helpful research assistant.

        Use the following context to answer the question.
        If the answer is not in the context, say you don't know.

        Context:
        {context}

        Researcher's Question: {question}

        Answer: Provide a comprehensive answer based on the research findings above.
        """
        )

        self.prompt_template = RAG_PROMPT #one  # Your implementation here

        # Create the chain
        self.chain = self.prompt_template | self.llm | StrOutputParser()

        logger.info("RAG Assistant initialized successfully")

    def _initialize_llm(self):
        """
        Initialize the LLM by checking for available API keys.
        Tries OpenAI, Groq, and Google Gemini in that order.
        """
        # Check for OpenAI API key
        if os.getenv("OPENAI_API_KEY"):
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            logger.info(f"Using OpenAI model: {model_name}")
            return ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GROQ_API_KEY"):
            model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            logger.info(f"Using Groq model: {model_name}")
            return ChatGroq(
                api_key=os.getenv("GROQ_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GOOGLE_API_KEY"):
            model_name = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
            logger.info(f"Using Google Gemini model: {model_name}")
            return ChatGoogleGenerativeAI(
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                model=model_name,
                temperature=0.0,
            )

        else:
            raise ValueError(
                "No valid API key found. Please set one of: OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )

    def add_documents(self, documents: List) -> None:
        """
        Add documents to the knowledge base.

        Args:
            documents: List of documents
        """
        self.vector_db.add_documents(documents)

    def invoke(self, input: str, n_results: int = 3) -> str:
        """
        Query the RAG assistant.

        Args:
            input: User's input
            n_results: Number of relevant chunks to retrieve

        Returns:
            Dictionary containing the answer and retrieved context
        """

        llm_answer = ""
        # TODO: Implement the RAG query pipeline
        # HINT: Use self.vector_db.search() to retrieve relevant context chunks
        # HINT: Combine the retrieved document chunks into a single context string
        # HINT: Use self.chain.invoke() with context and question to generate the response
        # HINT: Return a string answer from the LLM

        vector_result = self.vector_db.search(input,n_results)

        if not vector_result["documents"]:
            return "I don’t have relevant information to answer that."

        llm_answer = self.chain.invoke({
            "context": self.build_context(vector_result),
            "question": input
        })


        # Your implementation here
        return llm_answer

    def build_context(self, vector_result: dict) -> str:
        blocks = []

        for doc, meta, dist in zip(
                vector_result["documents"],
                vector_result["metadatas"],
                vector_result["distances"],
        ):
            blocks.append(
                f"""SOURCE: {meta.get("source_id", "unknown")}
                CHUNK: {meta.get("chunk_id", "n/a")}
                DISTANCE: {dist:.4f}
                CONTENT:
                {doc}""".strip()
            )

        return "\n\n---\n\n".join(blocks)

def main():
    """Main function to demonstrate the RAG assistant."""
    try:
        # Initialize the RAG assistant
        logger.info("Initializing RAG Assistant...")
        assistant = RAGAssistant()

        # Load sample documents
        logger.info("\nLoading documents...")
        sample_docs = load_documents()
        logger.info(f"Loaded {len(sample_docs)} sample documents")

        assistant.add_documents(sample_docs)

        done = False

        while not done:
            question = input("Enter a question or 'quit' to exit: ")
            if question.lower() == "quit":
                done = True
            else:
                result = assistant.invoke(question)
                print(result)

    except Exception as e:
        logger.error(f"Error running RAG assistant: {e}")
        logger.error("Make sure you have set up your .env file with at least one API key:")
        logger.error("- OPENAI_API_KEY (OpenAI GPT models)")
        logger.error("- GROQ_API_KEY (Groq Llama models)")
        logger.error("- GOOGLE_API_KEY (Google Gemini models)")


if __name__ == "__main__":
    main()
