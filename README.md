
# DataScienceGPT – AI-Powered Learning Assistant Using RAG

## Live Demo

[Launch DataScienceGPT](https://datasciencegpt-ai-powered-learning-assistant-v8ojedvynf94j7ihu.streamlit.app/)

## Project Overview

DataScienceGPT is an intelligent AI-powered learning assistant designed to help students, professionals, and aspiring data scientists learn Data Science, Machine Learning, Deep Learning, and Generative AI.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from a structured knowledge base and generate context-aware responses using Large Language Models.

It provides detailed explanations, practical examples, mathematical concepts, programming examples, learning roadmaps, and technical interview preparation through an interactive conversational interface.

## Problem Statement

Students learning Data Science and Generative AI often face challenges such as:

- Learning resources scattered across multiple platforms.
- Difficulty understanding complex technical concepts.
- Lack of structured learning roadmaps.
- Limited access to personalized learning assistance.
- Difficulty preparing for technical interviews.
- Inaccurate or unsupported responses from general-purpose chatbots.

DataScienceGPT addresses these challenges by providing a centralized, knowledge-based AI learning platform.

## Project Objectives

- Simplify complex Data Science and AI concepts.
- Provide structured learning from beginner to advanced levels.
- Generate context-aware answers using RAG.
- Reduce unsupported AI responses through document retrieval.
- Provide practical coding examples and workflows.
- Support technical interview preparation.
- Deliver a professional and interactive learning experience.

## Key Features

### Intelligent AI Chatbot

- Natural language question answering.
- Real-time progressive AI responses.
- Context-aware conversations.
- Detailed concept explanations.
- Follow-up questions and conversation history.

### RAG-Based Knowledge Retrieval

- Document loading and preprocessing.
- Text chunking.
- Semantic embeddings.
- Vector similarity search.
- BM25 keyword retrieval.
- Context-aware response generation.
- Source document references.

### Interactive Learning

- Definitions and simple meanings.
- Mathematical formulas.
- Real-world applications.
- Python and SQL examples.
- Step-by-step workflows.
- Advantages and limitations.
- Technical interview questions.

### Modern User Interface

- Responsive premium chat interface.
- Dark and light themes.
- Interactive learning topic cards.
- Searchable conversation history.
- New, rename, and delete conversations.
- Edit previous messages.
- Copy and regenerate responses.
- Stop response generation.
- English and Telugu language support.

## Knowledge Base

The knowledge base contains a structured beginner-to-advanced Data Science and Generative AI roadmap.

| Phase | Learning Module |
|---|---|
| 01 | Python Programming |
| 02 | Data Analysis, NumPy, Pandas and SQL |
| 03 | Mathematics, Statistics and Probability |
| 04 | Exploratory Data Analysis and Visualization |
| 05 | Machine Learning |
| 06 | Advanced Machine Learning |
| 07 | Deep Learning |
| 08 | Natural Language Processing |
| 09 | Transformers and Large Language Models |
| 10 | Generative AI |
| 11 | Retrieval-Augmented Generation |
| 12 | Agentic AI and LangGraph |
| 13 | MLOps and LLMOps |
| 14 | Portfolio and Technical Interview Preparation |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Application deployment |
| FastAPI | Backend API services |
| LangChain | Document processing and RAG components |
| Groq API | Large Language Model inference |
| Hugging Face | Embedding models |
| FAISS | Vector indexing and similarity search |
| BM25 | Keyword-based document retrieval |
| SQLite | Conversation storage |
| HTML | Frontend structure |
| CSS | Responsive interface styling |
| JavaScript | Interactive frontend and chat updates |
| GitHub | Version control |
| Streamlit Cloud | Cloud deployment |

## System Architecture

```text
Knowledge Base Documents
          |
          v
Document Loading
          |
          v
Text Preprocessing
          |
          v
Text Chunking
          |
          v
Embedding Generation
          |
          v
FAISS Vector Index
          |
          v
Document Retrieval <----- User Question
          |
          v
Relevant Context
          |
          v
Prompt + Groq LLM
          |
          v
AI-Generated Response
          |
          v
DataScienceGPT Interface
```

## How RAG Works

1. Document Loading:
   Loads educational documents from the knowledge base.

2. Text Chunking:
   Divides large documents into smaller, manageable text chunks.

3. Embedding Generation:
   Converts text chunks into numerical vector representations.

4. Vector Storage:
   Stores embeddings in a FAISS vector index.

5. User Query:
   Accepts natural language questions from the user.

6. Retrieval:
   Finds relevant knowledge base passages using semantic or keyword-based retrieval.

7. Context Augmentation:
   Combines retrieved information with the user's question.

8. Response Generation:
   Uses the Groq-powered LLM to generate a structured answer.

9. Source Display:
   Displays retrieved document references for additional verification.

## Project Structure

```text
DataScienceGPT/
│
├── .streamlit/
│   └── config.toml
├── cloud_ui/
├── data/
├── static/
├── tests/
├── app.py
├── server.py
├── cloud_bridge.py
├── rag_core.py
├── knowledge.py
├── store.py
├── run.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nidigallusandeep-arch/DataScienceGPT-AI-Powered-Learning-Assistant.git
```

### 2. Navigate to the Project

```bash
cd DataScienceGPT-AI-Powered-Learning-Assistant
```

### 3. Create a Virtual Environment

```bash
python3 -m venv myenv
```

### 4. Activate the Environment

macOS and Linux:

```bash
source myenv/bin/activate
```

Windows:

```bash
myenv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file and add:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit your API key to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

## Example Questions

- What is Python?
- Explain supervised and unsupervised learning.
- What is the difference between NumPy and Pandas?
- Explain SQL joins with examples.
- How does Random Forest work?
- What is gradient descent?
- Explain the Transformer architecture.
- What is Retrieval-Augmented Generation?
- What is the difference between RAG and fine-tuning?
- How does LangGraph work?
- Give me Machine Learning interview questions.

## Applications

- Personalized AI learning assistance.
- Data Science education.
- Self-paced technical training.
- Coding concept exploration.
- Technical interview preparation.
- Generative AI learning.
- Educational knowledge management.

## Advantages

- Centralized learning resources.
- Structured concept explanations.
- Knowledge-grounded AI responses.
- Interactive learning experience.
- Beginner-friendly interface.
- Supports multiple technical domains.
- Accessible through cloud deployment.

## Limitations

- Response quality depends on the knowledge base.
- Requires internet access for Groq inference.
- API rate limits may affect response generation.
- AI-generated answers require verification.
- Local conversation storage may reset when the cloud environment is replaced.

## Future Enhancements

- User authentication and personalized profiles.
- Learning progress tracking.
- AI-generated quizzes and assessments.
- Personalized learning roadmaps.
- Voice-based interaction.
- Advanced hybrid retrieval and reranking.
- RAG evaluation using RAGAS.
- Cloud-based persistent conversation storage.
- Personalized mock interviews.
- Multilingual learning support.

## Learning Outcomes

Through this project, I gained practical experience in:

- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Prompt Engineering
- Semantic Search
- Vector Databases
- Embedding Models
- Document Processing
- Backend API Development
- AI Application Development
- Cloud Deployment
- Git and GitHub

## Acknowledgments

Special thanks to Innomatics Research Labs for providing learning opportunities and guidance in Data Science and Generative AI.

## Author

**Nidigallu Sandeep**

Aspiring Data Scientist | Machine Learning | Generative AI

Passionate about building intelligent AI applications and solving real-world problems using Data Science and Artificial Intelligence.

## Conclusion

DataScienceGPT demonstrates how Retrieval-Augmented Generation and Large Language Models can be combined to build an intelligent educational assistant that makes technical learning more accessible, structured, and interactive.

---

If you find this project useful, consider giving the repository a star.
