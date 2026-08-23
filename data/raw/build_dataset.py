"""
Builds the curated OpenAI events dataset for TRACE.

V2: every event now points to its own primary/near-primary source rather
than a generic newsroom root (fixed per external review). Where the primary
OpenAI blog post URL is well-established and stable, it's used directly.
Where an event is a corporate/legal/financial matter without an OpenAI blog
post, a reputable news source is used instead, and `notes` says so.

`notes` legend:
  ""                    -> primary OpenAI source (openai.com), date confirmed
  "secondary source"    -> no OpenAI blog post exists for this kind of event
                           (funding, restructuring, personnel); reputable news
                           source used instead, date cross-checked across
                           multiple outlets
  "verify before publishing" -> lower confidence; spot-check before relying
                           on this for anything public-facing

Schema: event_id, date, year, title, description, source, source_type, notes
"""
import csv
from datetime import datetime

# (date, title, description, source, source_type, notes)
events = [
    ("2015-12-11", "OpenAI founded", "OpenAI is announced as a non-profit AI research company with the mission of ensuring artificial general intelligence benefits all of humanity.", "https://openai.com/index/introducing-openai/", "Company", ""),
    ("2016-04-27", "OpenAI Gym", "Release of Gym, an open-source toolkit for developing and comparing reinforcement learning algorithms.", "https://openai.com/index/openai-gym-beta/", "Research", ""),
    ("2016-06-21", "Concrete Problems in AI Safety", "Publication of a research agenda paper outlining practical problems in AI safety such as avoiding negative side effects and safe exploration.", "https://openai.com/index/concrete-ai-safety-problems/", "Safety", ""),
    ("2016-12-05", "Universe", "Release of Universe, a software platform for measuring and training AI agents across games, websites and other applications.", "https://openai.com/index/universe/", "Research", ""),
    ("2017-07-20", "Proximal Policy Optimization", "Introduction of PPO, a reinforcement learning algorithm that became a widely used default for policy optimization.", "https://openai.com/index/openai-baselines-ppo/", "Research", ""),
    ("2017-08-11", "OpenAI beats Dota 2 pros (1v1)", "An OpenAI bot defeats professional players in 1v1 Dota 2 at The International, demonstrating self-play reinforcement learning.", "https://openai.com/index/dota-2/", "Research", ""),
    ("2018-04-09", "OpenAI Charter", "Publication of the OpenAI Charter describing the principles guiding the organization toward safe and broadly beneficial AGI.", "https://openai.com/charter/", "Company", ""),
    ("2018-06-11", "GPT-1", "Paper 'Improving Language Understanding by Generative Pre-Training' introduces generative pre-training of a transformer language model.", "https://openai.com/index/language-unsupervised/", "Research", ""),
    ("2018-06-25", "OpenAI Five", "OpenAI Five, a team of five neural networks, begins defeating amateur human teams at full 5v5 Dota 2.", "https://openai.com/index/openai-five/", "Research", ""),
    ("2019-02-14", "GPT-2", "Announcement of GPT-2, a 1.5B-parameter language model, initially released in a staged manner citing misuse concerns.", "https://openai.com/index/better-language-models/", "Research", ""),
    ("2019-03-11", "OpenAI LP (capped-profit)", "OpenAI creates a capped-profit entity, OpenAI LP, to attract the capital needed to pursue its mission.", "https://openai.com/index/openai-lp/", "Company", ""),
    ("2019-04-13", "OpenAI Five beats world champions", "OpenAI Five defeats the reigning Dota 2 world champions OG in a live exhibition match.", "https://openai.com/index/openai-five-defeats-dota-2-world-champions/", "Research", ""),
    ("2019-07-22", "Microsoft invests $1B", "Microsoft announces a $1 billion investment and a multi-year partnership to build AGI-focused compute on Azure.", "https://openai.com/index/microsoft-invests-in-and-partners-with-openai-to-support-us-building-beneficial-agi/", "Company", ""),
    ("2019-11-05", "GPT-2 full release", "OpenAI releases the full 1.5B-parameter GPT-2 model after a staged release process.", "https://openai.com/index/gpt-2-1-5b-release/", "Research", ""),
    ("2020-04-30", "Jukebox", "Release of Jukebox, a neural net that generates music, including rudimentary singing, in a variety of genres and styles.", "https://openai.com/index/jukebox/", "Research", ""),
    ("2020-05-28", "GPT-3 paper", "Paper 'Language Models are Few-Shot Learners' introduces GPT-3, a 175B-parameter model with strong few-shot abilities.", "https://arxiv.org/abs/2005.14165", "Research", ""),
    ("2020-06-11", "OpenAI API", "Launch of the OpenAI API, providing commercial access to GPT-3 and marking the shift toward productization.", "https://openai.com/index/openai-api/", "Product", ""),
    ("2020-09-22", "Microsoft exclusive GPT-3 license", "Microsoft obtains an exclusive license to the underlying GPT-3 model.", "https://blogs.microsoft.com/blog/2020/09/22/microsoft-teams-up-with-openai-to-exclusively-license-gpt-3-language-model/", "Company", "secondary source"),
    ("2021-01-05", "DALL-E and CLIP", "Announcement of DALL-E, a model that creates images from text, and CLIP, which connects images and text.", "https://openai.com/index/dall-e/", "Research", ""),
    ("2021-06-29", "Codex powers GitHub Copilot", "OpenAI Codex, a model translating natural language to code, powers the launch of GitHub Copilot.", "https://github.blog/2021-06-29-introducing-github-copilot-ai-pair-programmer/", "Product", "secondary source"),
    ("2021-08-10", "Codex API", "Codex becomes available through the OpenAI API, expanding programmatic code-generation access.", "https://openai.com/index/openai-codex/", "Product", ""),
    ("2022-01-27", "InstructGPT", "Introduction of InstructGPT, aligning language models with human intent via reinforcement learning from human feedback.", "https://openai.com/index/instruction-following/", "Safety", ""),
    ("2022-04-06", "DALL-E 2", "Announcement of DALL-E 2, generating higher-resolution and more realistic images from text.", "https://openai.com/index/dall-e-2/", "Product", ""),
    ("2022-09-21", "Whisper", "Release of Whisper, an open-source automatic speech recognition system trained on large multilingual data.", "https://openai.com/index/whisper/", "Research", ""),
    ("2022-11-30", "ChatGPT", "Launch of ChatGPT as a free research preview built on GPT-3.5, triggering mass consumer adoption of generative AI.", "https://openai.com/index/chatgpt/", "Product", ""),
    ("2023-02-01", "ChatGPT Plus", "Introduction of ChatGPT Plus, a $20/month subscription offering faster and more reliable access.", "https://openai.com/index/chatgpt-plus/", "Product", ""),
    ("2023-03-01", "ChatGPT & Whisper APIs", "Release of the ChatGPT API (gpt-3.5-turbo) and Whisper API for developers.", "https://openai.com/index/introducing-chatgpt-and-whisper-apis/", "Product", ""),
    ("2023-03-14", "GPT-4", "Launch of GPT-4, a large multimodal model accepting image and text inputs with substantially stronger reasoning.", "https://openai.com/index/gpt-4-research/", "Research", ""),
    ("2023-03-23", "ChatGPT plugins", "Introduction of plugins that let ChatGPT access third-party tools and live information.", "https://openai.com/index/chatgpt-plugins/", "Product", ""),
    ("2023-05-18", "ChatGPT iOS app", "Release of the official ChatGPT app for iOS, broadening mobile access.", "https://openai.com/index/introducing-the-chatgpt-app-for-ios/", "Product", ""),
    ("2023-07-05", "Superalignment team", "OpenAI announces a Superalignment team dedicated to steering and controlling superintelligent AI.", "https://openai.com/index/introducing-superalignment/", "Safety", ""),
    ("2023-09-25", "Voice and vision in ChatGPT", "ChatGPT gains the ability to see, hear and speak with image understanding and voice conversations.", "https://openai.com/index/chatgpt-can-now-see-hear-and-speak/", "Product", ""),
    ("2023-10-19", "DALL-E 3", "DALL-E 3 becomes available in ChatGPT and the API, integrating natively for image generation.", "https://openai.com/index/dall-e-3-is-now-available-in-chatgpt-plus-and-enterprise/", "Product", ""),
    ("2023-11-06", "DevDay: GPT-4 Turbo and GPTs", "First DevDay introduces GPT-4 Turbo, custom GPTs, the Assistants API and a 128K context window.", "https://openai.com/index/new-models-and-developer-products-announced-at-devday/", "Product", ""),
    ("2023-11-17", "Sam Altman removed as CEO", "The board removes Sam Altman as CEO, triggering a leadership crisis at OpenAI.", "https://www.reuters.com/technology/openai-ceo-sam-altman-abruptly-departs-2023-11-17/", "Company", "secondary source"),
    ("2023-11-22", "Sam Altman reinstated", "Sam Altman returns as CEO following employee and investor pressure, with a reconstituted board.", "https://openai.com/index/openai-announces-leadership-transition/", "Company", ""),
    ("2024-02-15", "Sora announced", "Announcement of Sora, a text-to-video model capable of generating minute-long high-fidelity video.", "https://openai.com/index/sora-first-impressions/", "Research", ""),
    ("2024-05-13", "GPT-4o", "Launch of GPT-4o ('omni'), a natively multimodal model handling text, audio and vision in real time.", "https://openai.com/index/hello-gpt-4o/", "Product", ""),
    ("2024-07-18", "GPT-4o mini", "Release of GPT-4o mini, a smaller and cheaper model that replaces GPT-3.5 Turbo in ChatGPT.", "https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/", "Product", ""),
    ("2024-09-12", "o1-preview", "Introduction of the o1 reasoning models (o1-preview and o1-mini) that think step by step before answering.", "https://openai.com/index/introducing-openai-o1-preview/", "Research", ""),
    ("2024-12-05", "o1 and ChatGPT Pro", "Full o1 model ships alongside ChatGPT Pro, a $200/month tier for heavy reasoning use.", "https://openai.com/index/o1-and-new-tools-for-chatgpt-pro/", "Product", ""),
    ("2024-12-09", "Sora public release", "Sora becomes publicly available to ChatGPT Plus and Pro users.", "https://openai.com/index/sora-is-here/", "Product", ""),
    ("2024-12-20", "o3 announced", "OpenAI previews o3, a reasoning model posting state-of-the-art results on math and coding benchmarks, on the final day of its '12 Days of OpenAI' livestream event.", "https://techcrunch.com/2024/12/20/openai-announces-new-o3-model/", "Research", "secondary source; livestreamed reveal, no single OpenAI blog post for this specific announcement"),
    ("2025-01-21", "Stargate", "Announcement of Stargate, a plan to invest up to $500B over four years in US AI data-center infrastructure.", "https://openai.com/index/announcing-the-stargate-project/", "Infrastructure", ""),
    ("2025-01-23", "Operator", "Launch of Operator, an agent that can autonomously use a web browser to complete tasks.", "https://openai.com/index/introducing-operator/", "Product", ""),
    ("2025-01-31", "o3-mini", "Release of o3-mini, a cost-efficient reasoning model, to ChatGPT and API users.", "https://openai.com/index/openai-o3-mini/", "Product", ""),
    ("2025-02-02", "Deep Research", "Launch of Deep Research, an agent that synthesizes large amounts of online information into multi-step reports.", "https://openai.com/index/introducing-deep-research/", "Product", ""),
    ("2025-02-27", "GPT-4.5 (Orion)", "Research preview of GPT-4.5, a large model emphasizing reduced hallucination and better instruction following.", "https://openai.com/index/introducing-gpt-4-5/", "Research", ""),
    ("2025-03-31", "SoftBank $40B round", "SoftBank leads a funding round of up to $40B, contingent on OpenAI's conversion to a for-profit structure.", "https://www.cnbc.com/2025/03/31/openai-funding-could-be-cut-by-10-billion-if-for-profit-move-lags.html", "Company", "secondary source"),
    ("2025-04-14", "GPT-4.1", "Release of the GPT-4.1 family via the API, specialized for coding and instruction following.", "https://openai.com/index/gpt-4-1/", "Product", ""),
    ("2025-04-16", "o3 and o4-mini", "Full o3 and o4-mini reasoning models ship as vision-capable models to paid users and the API.", "https://openai.com/index/introducing-o3-and-o4-mini/", "Research", ""),
    ("2025-05-16", "Codex (cloud agent)", "Research preview of Codex, a cloud-based software engineering agent that can work on many tasks in parallel.", "https://openai.com/index/introducing-codex/", "Product", ""),
    ("2025-06-10", "o3-pro", "Release of o3-pro, a version of o3 that uses more compute for the most reliable responses.", "https://help.openai.com/en/articles/9624314-model-release-notes", "Product", ""),
    ("2025-07-17", "ChatGPT Agent", "Operator and Deep Research merge into a unified ChatGPT Agent that can both research and act via a virtual computer.", "https://openai.com/index/introducing-chatgpt-agent/", "Product", ""),
    ("2025-08-05", "gpt-oss open-weight models", "Release of gpt-oss-120b and gpt-oss-20b, OpenAI's first open-weight reasoning models since GPT-2.", "https://openai.com/index/introducing-gpt-oss/", "Research", ""),
    ("2025-08-07", "GPT-5", "Launch of GPT-5, a unified model that automatically routes between fast and deep-reasoning modes.", "https://openai.com/index/introducing-gpt-5/", "Product", ""),
    ("2025-10-21", "ChatGPT Atlas", "OpenAI enters the browser market with ChatGPT Atlas, embedding ChatGPT directly into web browsing.", "https://openai.com/index/introducing-chatgpt-atlas/", "Product", ""),
    ("2025-10-28", "For-profit recapitalization", "OpenAI completes its recapitalization into OpenAI Group PBC, controlled by the nonprofit OpenAI Foundation; Microsoft holds ~27%.", "https://techcrunch.com/2025/10/28/openai-completes-its-for-profit-recapitalization/", "Company", "secondary source"),
    ("2025-11-12", "GPT-5.1", "Release of GPT-5.1 with a warmer default tone and adaptive reasoning in the Instant model.", "https://openai.com/index/gpt-5-1/", "Product", ""),
    ("2025-12-11", "GPT-5.2", "Release of GPT-5.2, targeting improvements in agentic, multi-step and professional knowledge work.", "https://openai.com/index/introducing-gpt-5-2/", "Product", ""),
    ("2025-12-04", "'Code Red' reprioritization", "Sam Altman reportedly declares an internal 'Code Red', reprioritizing resources toward ChatGPT quality as competitive pressure from Gemini 3 intensified.", "https://en.wikipedia.org/wiki/GPT-5.2", "Company", "secondary source; media reports, not an OpenAI statement"),
    ("2026-02-05", "GPT-5.3-Codex", "Launch of GPT-5.3-Codex, a coding-focused agentic model OpenAI says was the first instrumental in creating itself.", "https://openai.com/index/introducing-gpt-5-3-codex/", "Product", ""),
    ("2026-03-05", "GPT-5.4 (Thinking and Pro)", "Release of GPT-5.4 Thinking and Pro models aimed at professional work, computer use and long-running agents.", "https://openai.com/index/introducing-gpt-5-4/", "Product", ""),
    ("2026-04-23", "GPT-5.5 ('Spud')", "Launch of GPT-5.5, codenamed Spud, OpenAI's strongest agentic coding model to date at release.", "https://openai.com/index/introducing-gpt-5-5/", "Product", ""),
    ("2026-06-26", "GPT-5.6 limited preview", "OpenAI previews the GPT-5.6 family (Sol, Terra, Luna) in a government-gated limited preview via API and Codex, citing cybersecurity capability review.", "https://openai.com/index/previewing-gpt-5-6-sol/", "Safety", ""),
    ("2026-07-09", "GPT-5.6 general availability", "GPT-5.6 Sol, Terra and Luna reach general availability across ChatGPT, Codex and the API following the government safety review.", "https://openai.com/index/gpt-5-6/", "Product", ""),
]

rows = []
for i, (date, title, desc, source, stype, notes) in enumerate(events, start=1):
    year = datetime.strptime(date, "%Y-%m-%d").year
    rows.append({
        "event_id": i,
        "date": date,
        "year": year,
        "title": title,
        "description": desc,
        "source": source,
        "source_type": stype,
        "notes": notes,
    })

with open("openai_events.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["event_id", "date", "year", "title", "description", "source", "source_type", "notes"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} events to openai_events.csv")
from collections import Counter
print("source_type counts:")
for k, v in Counter(r["source_type"] for r in rows).most_common():
    print(f"  {k}: {v}")
flagged = [r for r in rows if r["notes"]]
print(f"\n{len(flagged)} events have a notes flag (secondary source or verify-before-publishing):")
for r in flagged:
    print(f"  [{r['date']}] {r['title']}: {r['notes']}")