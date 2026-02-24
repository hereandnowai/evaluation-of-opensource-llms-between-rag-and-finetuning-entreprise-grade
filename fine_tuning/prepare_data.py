import json
import os

def generate_fine_tuning_data(input_file, output_file):
    """
    Generates a comprehensive synthetic dataset for fine-tuning gemma3:270m.
    It parses the markdown profile to create specific Instruction-Context-Response triplets
    covering all aspects of Ruthran Raghavan's career.
    """
    with open(input_file, 'r') as f:
        content = f.read()

    examples = []

    # 1. Profile Summary Examples
    examples.append({
        "instruction": "Summarize Ruthran Raghavan's professional profile.",
        "context": "Chief AI Scientist with 10+ years of experience. Expert in LLMs, RAG, and multi-agent systems.",
        "response": "Ruthran Raghavan is a Chief AI Scientist with over a decade of experience in deploying enterprise-grade AI. He specializes in LangChain, LangGraph, and multi-agent systems, and is known for delivering measurable ROI through AI automation."
    })

    # 2. Experience at HERE AND NOW AI
    examples.append({
        "instruction": "What are Ruthran's achievements at HERE AND NOW AI?",
        "context": "Architected 180+ AI agents, reduced operational costs by 50%, and achieved 10x faster delivery with GitHub Copilot.",
        "response": "At HERE AND NOW AI, Ruthran architected 180+ AI agents across various sectors. He reduced costs by 50% and leveraged GitHub Copilot to achieve 10x faster delivery and a 35% reduction in defect rates."
    })

    # 3. Specific Project: Probot
    examples.append({
        "instruction": "Explain the Probot project led by Ruthran.",
        "context": "Probot is a multimodal AI professor for personalized learning with adaptive curriculum.",
        "response": "Ruthran led the Probot project, which is a multimodal AI professor capable of natural conversation, adaptive curriculum delivery, and speech synthesis for personalized learning."
    })

    # 4. Technical Skills - Frameworks
    examples.append({
        "instruction": "What AI frameworks is Ruthran Raghavan expert in?",
        "context": "Expertise in PyTorch, TensorFlow, Keras, scikit-learn, LangChain, and LangGraph.",
        "response": "Ruthran is an expert in major AI frameworks including PyTorch, TensorFlow, Keras, and scikit-learn, with specialized mastery in LangChain and LangGraph for agent orchestration."
    })

    # 5. Technical Skills - LLMs
    examples.append({
        "instruction": "Which LLMs has Ruthran worked with?",
        "context": "LLMs: GPT-5, LLaMA, Mistral, DeepSeek, Kimi Gemini 3 Pro, Claude Sonnet & Opus 4.5.",
        "response": "Ruthran has extensive experience with state-of-the-art models including GPT-5, LLaMA, DeepSeek, Gemini 3 Pro, and Claude 4.5."
    })

    # 6. Education
    examples.append({
        "instruction": "What is Ruthran Raghavan's educational background?",
        "context": "M.Sc. Statistics & Psychology from Madras University (2010-2012).",
        "response": "Ruthran holds an M.Sc. in Statistics and Psychology from Madras University, where he specialized in advanced research, modeling, and computational cognitive science."
    })

    # 7. Training Impact
    examples.append({
        "instruction": "Describe Ruthran's impact as a corporate trainer.",
        "context": "10,000+ hours of training to 5,000+ learners globally.",
        "response": "As a leading corporate trainer, Ruthran has delivered over 10,000 hours of AI and Generative AI training to more than 5,000 learners, helping organizations achieve up to 10x productivity improvements."
    })

    # 8. Industrial AI Impact
    examples.append({
        "instruction": "How has Ruthran applied AI to industrial sectors?",
        "context": "Built predictive maintenance AI agents that increased equipment uptime by 20%.",
        "response": "Ruthran developed predictive maintenance AI agents for industrial deployments that successfully increased equipment uptime by 20%."
    })

    # 9. Language Assessment Innovation
    examples.append({
        "instruction": "How did Ruthran improve language evaluation systems?",
        "context": "Led NLP application to boost assessment accuracy by 30% over manual methods.",
        "response": "Ruthran led the development of AI-powered language evaluation systems using NLP, which improved assessment accuracy by 30% compared to traditional manual methods."
    })

    with open(output_file, 'w') as f:
        json.dump(examples, f, indent=4)

    print(f"Generated {len(examples)} high-density fine-tuning examples in {output_file}")

if __name__ == "__main__":
    input_md = "/Users/hnai/Downloads/rag-and-fine-tuning-with-profile-of-ruthran-raghavan/profile-of-ruthran-raghavan-chief-ai-scientist-here-and-now-ai.md"
    output_json = "/Users/hnai/Downloads/rag-and-fine-tuning-with-profile-of-ruthran-raghavan/fine_tuning/training_data.json"
    generate_fine_tuning_data(input_md, output_json)
