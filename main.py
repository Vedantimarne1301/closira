"""
main.py
-------
Interactive CLI for the Bloom Aesthetics AI workflow.

Usage:
    python main.py

Commands during chat:
    /qualify   – start lead qualification flow
    /summary   – print session summary and exit
    /exit      – exit without summary
    /help      – show commands
"""

import json
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from models import Stage
from workflow import BloomWorkflow

load_dotenv()
console = Console()


WELCOME = """
╔══════════════════════════════════════════════════════════╗
║          🌸  Bloom Aesthetics Clinic — AI Chat           ║
║          Powered by Closira  •  Demo Workflow            ║
╚══════════════════════════════════════════════════════════╝

Type your message to chat with Bloom.
Commands: /qualify  /summary  /exit  /help
"""

HELP_TEXT = """
Available commands:
  /qualify   Start the lead qualification flow
  /summary   Generate and display session summary, then exit
  /exit      Exit without generating a summary
  /help      Show this help message
"""


def print_bloom(message: str):
    console.print(Panel(
        Text(message, style="white"),
        title="[bold pink1]🌸 Bloom[/bold pink1]",
        border_style="pink1",
        padding=(0, 1),
    ))


def print_user(message: str):
    console.print(f"[bold cyan]You:[/bold cyan] {message}\n")


def print_escalation_log(workflow: BloomWorkflow):
    if workflow.state.escalation:
        esc = workflow.state.escalation
        console.print(Panel(
            f"[bold]Category:[/bold] {esc.category}\n"
            f"[bold]Reason:[/bold] {esc.reason}",
            title="[bold red]⚠ Escalation Triggered[/bold red]",
            border_style="red",
        ))


def print_summary(summary: dict):
    lines = [
        f"[bold]Customer Intent:[/bold] {summary.get('customer_intent', 'N/A')}",
        "",
        "[bold]Key Details Collected:[/bold]",
    ]
    kd = summary.get("key_details_collected", {})
    for k, v in kd.items():
        lines.append(f"  • {k.replace('_', ' ').title()}: {v}")

    gaps = summary.get("sop_gaps_identified", [])
    lines.append(f"\n[bold]SOP Gaps Identified:[/bold] {', '.join(gaps) if gaps else 'None'}")
    lines.append(f"\n[bold]Escalation Triggered:[/bold] {summary.get('escalation_triggered', False)}")
    if summary.get("escalation_reason"):
        lines.append(f"[bold]Escalation Reason:[/bold] {summary['escalation_reason']}")
    lines.append(f"\n[bold]Recommended Next Action:[/bold] {summary.get('recommended_next_action', 'N/A')}")
    lines.append(f"[bold]Session Sentiment:[/bold] {summary.get('session_sentiment', 'N/A')}")

    console.print(Panel(
        "\n".join(lines),
        title="[bold green]📋 Session Summary[/bold green]",
        border_style="green",
        padding=(0, 1),
    ))



def check_env():
    if not os.getenv("GROQ_API_KEY"):
        console.print(
            "[bold red]Error:[/bold red] GROQ_API_KEY not found.\n"
            "Create a .env file with: GROQ_API_KEY=gsk_...\n"
            "Get your free key at: https://console.groq.com/keys"
        )
        sys.exit(1)


def main():
    check_env()
    console.print(WELCOME, style="bold")

    workflow = BloomWorkflow()

    # Opening message from Bloom
    opening = (
        "Hello! Welcome to Bloom Aesthetics Clinic. I'm Bloom, your virtual assistant. "
        "How can I help you today? Whether you have questions about our treatments, pricing, "
        "or would like to book an appointment — I'm here to help! 😊"
    )
    print_bloom(opening)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input:
            continue

        # Commands
        if user_input.lower() == "/exit":
            console.print("[dim]Goodbye! 🌸[/dim]")
            break

        elif user_input.lower() == "/help":
            console.print(HELP_TEXT)
            continue

        elif user_input.lower() == "/qualify":
            response = workflow.start_qualification()
            print_bloom(response)
            continue

        elif user_input.lower() == "/summary":
            console.print("[dim]Generating session summary...[/dim]\n")
            summary = workflow.generate_summary()
            print_summary(summary)
            if workflow.state.escalation:
                print_escalation_log(workflow)
            # Also save summary as JSON
            with open("session_summary.json", "w") as f:
                json.dump(summary, f, indent=2)
            console.print("[dim]Summary saved to session_summary.json[/dim]")
            break

        else:
            print_user(user_input)
            response = workflow.handle_message(user_input)
            print_bloom(response)

            # Print escalation log if just triggered
            if workflow.state.escalation and workflow.state.stage == Stage.ESCALATED:
                print_escalation_log(workflow)


if __name__ == "__main__":
    main()