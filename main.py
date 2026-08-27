from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summary, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

def run_pipeline(source: str, language :str ="english")->dict:
    print("starting AI video assistant")
    chunks=process_input(source)
    transcript= transcribe_all(chunks,language=language)
    print(f"raw transcription (first 300 characters ) {transcript[:300]}")
    title=generate_title(transcript)
    summary_text=summary(transcript)
    action_item=extract_action_items(transcript)
    decisions=extract_decisions(transcript)
    questions=extract_questions(transcript)
    rag_chain=build_rag_chain(transcript)
    return{
        "title": title,
        "transcript": transcript,
        "summary": summary_text,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,

    }

if __name__ =="__main__":
    source=input("enter youtube URL or local file path")
    language=input("LANGUAGE (english/hinglish): ").strip() or "english"
    result=run_pipeline(source,language)
    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # CHAT WITH MEETING VIA RAG
    print("\n chat with meeting(type 'exit' to quit)\n")
    rag_chain= result["rag_chain"]
    while True:
        question= input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")













