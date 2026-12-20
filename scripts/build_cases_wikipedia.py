"""Writes evals/cases_wikipedia.csv and checks every evidence quote against the parsed text of its file.
Unanswerable cases list words that must not appear anywhere in the Wikipedia set or the Tarang corpus.
Doc ids carry the prefix used in the combined index: 'wikipedia/<file>'.
    uv run python scripts/build_cases_wikipedia.py
"""
import csv, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from askdocs.parse import parse

DOCS = ROOT / "data" / "wikipedia" / "docs"
MR, GU, CH, DS, SK, MA, PA, RB = ("Maurya_Empire.html", "Gupta_Empire.html", "Chola_dynasty.pdf", "Delhi_Sultanate.pdf",
                                  "Sikh_Empire.html", "Maratha_Empire.pdf", "Partition_of_India.html", "Indian_Rebellion_of_1857.html")
# (type, question, answer, evidence list of 'file::quote', absent_terms)
C = [
("single", "What was the capital of the Maurya Empire?", "Pataliputra (near present-day Patna).", [MR+"::Pataliputra (near present-day Patna )"], []),
("single", "Who was the last Maurya emperor?", "Brihadratha, the ninth and last.", [MR+"::Brihadratha (ninth & last)"], []),
("single", "When was the Kalinga War?", "261 BCE.", [MR+"::Kalinga War | 261 BCE"], []),
("single", "Who assassinated Brihadratha, and when?", "Pushyamitra Shunga, in 185 BCE.", [MR+"::Assassination of Brihadratha by Pushyamitra Shunga | 185 BCE"], []),
("single", "When was Chandragupta I crowned?", "26 February 320.", [GU+"::Coronation of Chandragupta I | 26 February 320"], []),
("single", "What was the population of the Gupta Empire in the 5th century?", "75,000,000.", [GU+"::Population • 5th century | 75,000,000"], []),
("single", "Which city became a Gupta capital after 455?", "Ayodhya.", [GU+"::Pataliputra Ayodhya (after 455)"], []),
("single", "What are the periods of the Delhi Sultanate?", "Mamluk (1206-1290), Khalji (1290-1320), Tughlaq (1320-1414), Sayyid (1414-1451) and Lodi.", [DS+"::Mamluk (1206–1290), Khalji (1290–1320), Tughlaq (1320–1414), Sayyid (1414–1451)"], []),
("single", "On what date was the Battle of Panipat that ended the Delhi Sultanate?", "21 April 1526.", [DS+"::Battle of Panipat 21 April 1526"], []),
("single", "Who was the first sultan of Delhi?", "Qutb ud-Din Aibak (1206-1210).", [DS+"::1206–1210 Qutb ud-Din Aibak (first)"], []),
("single", "Which city was the Delhi Sultanate's capital from 1327 to 1334?", "Daulatabad.", [DS+"::Daulatabad (1327–1334)"], []),
("single", "Who were the first and last maharajas of the Sikh Empire?", "Ranjit Singh was first and Duleep Singh was last.", [SK+"::Ranjit Singh (first)", SK+"::Duleep Singh (last)"], []),
("single", "When did Ranjit Singh capture Lahore?", "7 July 1799.", [SK+"::Capture of Lahore by Ranjit Singh | 7 July 1799"], []),
("single", "When was Shivaji crowned?", "6 June 1674.", [MA+"::Coronation of Shivaji 6 June 1674"], []),
("single", "When was the Treaty of Bhopal signed?", "7 January 1738.", [MA+"::Treaty of Bhopal 7 January 1738"], []),
("single", "Who was the last Peshwa?", "Baji Rao II (1803-1818).", [MA+"::1803–1818 (last) Baji Rao II"], []),
("single", "When did the two countries legally come into existence after the partition of India?", "At midnight on 14-15 August 1947.", [PA+"::legally came into existence at midnight on 14–15 August 1947"], []),
("single", "How many people were displaced by the partition of India?", "12 to 20 million.", [PA+"::12–20 million displaced"], []),
("single", "When did the Indian Rebellion of 1857 start and end?", "10 May 1857 to 1 November 1858.", [RB+"::10 May 1857 ( 1857-05-10 ) – 1 November 1858"], []),
("single", "Which three kingdoms are the Three Crowned Kings of Tamilakam?", "The Chola, the Chera and the Pandya.", [CH+"::along with the Chera and Pandya"], []),
("single", "Which river valley was the heartland of the Cholas?", "The fertile valley of the Kaveri River.", [CH+"::The heartland of the Cholas was the fertile valley of the Kaveri River"], []),
("multi", "Which two empires had Pataliputra as their capital?", "The Maurya Empire and the Gupta Empire.", [MR+"::Pataliputra (near present-day Patna )", GU+"::Capital | Pataliputra Ayodhya (after 455)"], []),
("multi", "Which started earlier, the Maurya Empire or the Gupta Empire?", "The Maurya Empire (c. 321 BCE) started about 560 years before the Gupta Empire (c. 240 CE).", [MR+"::Maurya Empire c. 321 BCE – 185 BCE", GU+"::Gupta Empire c. 240 – c. 579"], []),
("multi", "Which ended first, the Maratha Empire or the Sikh Empire?", "The Maratha Empire (dissolved 1818); the Sikh Empire ended in 1849.", [MA+"::Dissolution of the Marathas 1818", SK+"::End of Second Anglo-Sikh War | 29 March 1849"], []),
("unanswerable", "What was the capital of the Aztec Empire?", "The documents do not say.", [], ["tenochtitlan"]),
("unanswerable", "Who won the 2011 Cricket World Cup final?", "The documents do not say.", [], ["2011 cricket world cup"]),
("unanswerable", "How many gold dinaras did the Gupta treasury hold at its peak?", "The documents do not say.", [], ["treasury held", "dinaras in the treasury"]),
]


def norm(t): return re.sub(r"\s+", " ", t).strip()
def text(f): return "\n".join(b.text for b in parse(f, (DOCS / f).read_bytes()))


def main():
    cache, bad, rows = {}, 0, []
    for i, (t, q, a, ev, absent) in enumerate(C, 1):
        out = []
        for e in ev:
            f, quote = e.split("::", 1)
            cache.setdefault(f, norm(text(f)))
            if norm(quote) not in cache[f]:
                print(f"BAD evidence W{i:03d}: {e}"); bad += 1
            out.append(f"wikipedia/{f}::{quote}")
        if absent:
            alltext = " ".join(norm(text(p.name)).lower() for p in DOCS.iterdir())
            for w in absent:
                if w in alltext: print(f"PRESENT term in W{i:03d}: {w}"); bad += 1
        rows.append([f"W{i:03d}", "wikipedia", t, q, a, "yes" if ev else "no", " || ".join(out), ""])
    if bad: sys.exit(1)
    with (ROOT / "evals" / "cases_wikipedia.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["id", "corpus", "type", "question", "answer", "answerable", "evidence", "history"]); w.writerows(rows)
    print(len(rows), "cases")

main()
