"""Naive Bayes on a tiny mailbox (lesson 9). Standard library only; the HM_09 notebook uses the same code.

Bag of words: each class has one word table. Probabilities are exact Fractions, so the numbers on the slides
(1/54, 2/243, 56%) come out exactly. Laplace smoothing with k: P(w | y) = (c(w, y) + k) / (c(y) + k·|V|).
Words that are not in the vocabulary are skipped for both classes.
Self-check: python3 nb_engine.py
"""
import math
from collections import Counter
from fractions import Fraction as Fr

CLASSES = ("spam", "ham")

# The lesson 9 mailbox: 2 spam, 4 ham, 7 words in the vocabulary.
MAILBOX = [
    ("spam", "מבצע חינם כסף"),
    ("spam", "כסף חינם עכשיו"),
    ("ham", "פגישה מחר"),
    ("ham", "שיעור חינם מחר"),
    ("ham", "שיעור עכשיו"),
    ("ham", "כסף פגישה"),
]


# HM_09 part 5: an invented English mailbox (1/3 spam), split once into train / held-out / test.
# Some emails mix both vocabularies on purpose ("skip the meeting tonight and earn cash from home").
MAILBOX_EN = {
    "train": [
        ("spam", "win a free iphone now click here"),
        ("spam", "you won a cash prize claim your money today"),
        ("spam", "cheap loans approved instantly no credit check"),
        ("spam", "lose weight fast with this one pill"),
        ("spam", "urgent verify your account password now"),
        ("spam", "limited offer buy one get one free today only"),
        ("spam", "make money from home earn cash fast"),
        ("spam", "congratulations you are selected for a free cruise"),
        ("spam", "click here to claim your free gift card"),
        ("spam", "hot singles in your area are waiting"),
        ("spam", "double your bitcoin in one day guaranteed"),
        ("spam", "cheap meds online no prescription needed"),
        ("spam", "your account is suspended click to verify now"),
        ("spam", "exclusive deal save ninety percent today"),
        ("spam", "earn money fast work from home no experience"),
        ("spam", "free trial pills lose weight while you sleep"),
        ("ham", "meeting moved to tomorrow at ten"),
        ("ham", "can you send me the homework for tomorrow"),
        ("ham", "lunch today with the team at noon"),
        ("ham", "the lecture slides are on the course website"),
        ("ham", "are you free tomorrow for coffee"),
        ("ham", "please review the report before the meeting"),
        ("ham", "mom says dinner is at seven on friday"),
        ("ham", "your order has shipped and will arrive tomorrow"),
        ("ham", "the exam will cover lessons one to nine"),
        ("ham", "thanks for the help with the project"),
        ("ham", "reminder the dentist appointment is on monday"),
        ("ham", "can we move our call to next week"),
        ("ham", "the kids have a school trip on thursday"),
        ("ham", "here are the notes from class today"),
        ("ham", "i will be late to the office today"),
        ("ham", "happy birthday hope you have a great day"),
        ("ham", "your bank statement for march is ready"),
        ("ham", "the project deadline is next friday"),
        ("ham", "let me know if the time works for you"),
        ("ham", "see you at the gym tomorrow morning"),
        ("ham", "the meeting notes are attached"),
        ("ham", "can you pick up milk on the way home"),
        ("ham", "the course grades will be posted next week"),
        ("ham", "we need to book the room for the seminar"),
        ("ham", "thank you for your payment receipt attached"),
        ("ham", "the train is delayed i will call you"),
        ("ham", "please sign the form and send it back"),
        ("ham", "our team won the game last night"),
        ("ham", "dinner tomorrow with my parents are you coming"),
        ("ham", "the homework solution is on the website"),
        ("ham", "your password was changed if this was you ignore this"),
        ("ham", "the office is closed on monday for the holiday"),
    ],
    "held_out": [
        ("spam", "winner winner claim your cash prize now"),
        ("spam", "skip the meeting tonight and earn cash from home"),
        ("spam", "get rich quick guaranteed cash every day"),
        ("spam", "dear friend i need your help to transfer money"),
        ("spam", "you have been chosen for a free vacation click here"),
        ("spam", "students get cheap homework help click here now"),
        ("spam", "final notice your prize is waiting claim now"),
        ("ham", "i shared the slides for the meeting with you"),
        ("ham", "do you want to watch a movie on friday"),
        ("ham", "you won the office raffle prize"),
        ("ham", "i can lend you the money until friday"),
        ("ham", "we have a free hour before the lecture"),
        ("ham", "the library book is due next week"),
        ("ham", "great work on the presentation today"),
        ("ham", "send me the report when it is ready"),
        ("ham", "the doctor called about your appointment"),
        ("ham", "lets meet at the cafe near the office"),
        ("ham", "your account statement is available online"),
        ("ham", "the new schedule for the course is attached"),
        ("ham", "call me when you get home"),
        ("ham", "can you help me with the homework question"),
    ],
    "test": [
        ("spam", "instant approval loan cash today apply now"),
        ("spam", "free money no strings attached click now"),
        ("spam", "tired of the office make money while you sleep"),
        ("spam", "investment opportunity guaranteed profit act fast"),
        ("spam", "your package is on hold pay fee now click link"),
        ("spam", "hi mom i lost my phone send money to this number now"),
        ("spam", "claim your reward points before they expire click here"),
        ("ham", "the meeting is cancelled see you next week"),
        ("ham", "thanks for dinner last night it was great"),
        ("ham", "your subscription renewal receipt"),
        ("ham", "the project meeting is at noon in room four"),
        ("ham", "please bring your laptop to class tomorrow"),
        ("ham", "we got a great offer on the new car"),
        ("ham", "the lab report is due on thursday"),
        ("ham", "i left my keys at your place"),
        ("ham", "your order is ready for pickup today"),
        ("ham", "our weekly team call is moved to friday"),
        ("ham", "can i borrow your notes from the lecture"),
        ("ham", "free pizza for the team today click the link to sign up"),
        ("ham", "the bank will call to verify your account"),
        ("ham", "the photos from the trip are online"),
    ],
}


def words(text):
    return text.split()


class NaiveBayes:
    def __init__(self, mails, k=0):
        self.k = Fr(str(k))
        self.docs = Counter(y for y, _ in mails)
        self.counts = {y: Counter() for y in CLASSES}
        for y, text in mails:
            self.counts[y].update(words(text))
        self.total = {y: sum(self.counts[y].values()) for y in CLASSES}
        self.vocab = sorted(set(self.counts["spam"]) | set(self.counts["ham"]))

    def prior(self, y):
        return Fr(self.docs[y], sum(self.docs.values()))

    def p(self, w, y):
        """P(w | y), smoothed with k. None when the class has no words at all (0/0)."""
        den = self.total[y] + self.k * len(self.vocab)
        return (self.counts[y][w] + self.k) / den if den else None

    def steps(self, text):
        """The race: one row per word. Each row has P(w | y) and the running product for both classes.
        Unknown words get a row with known=False and change nothing."""
        run = {y: self.prior(y) for y in CLASSES}
        rows = [dict(word=None, known=True, p={y: run[y] for y in CLASSES}, run=dict(run))]
        for w in words(text):
            known = w in self.vocab
            p = {y: self.p(w, y) if known else None for y in CLASSES}
            if known:
                for y in CLASSES:
                    run[y] = run[y] * p[y] if p[y] is not None else Fr(0)
            rows.append(dict(word=w, known=known, p=p, run=dict(run)))
        return rows

    def joint(self, text):
        return self.steps(text)[-1]["run"]

    def posterior(self, text):
        """P(y | words). None when both products are 0 (0/0: nothing to normalize)."""
        j = self.joint(text)
        s = sum(j.values())
        return {y: j[y] / s for y in CLASSES} if s else None


def log(x):
    return math.log(x) if x > 0 else -math.inf


def pct(x):
    return "—" if x is None else f"{100 * float(x):.0f}%"


if __name__ == "__main__":
    m = NaiveBayes(MAILBOX, 0)
    assert len(m.vocab) == 7 and m.total == {"spam": 6, "ham": 9}
    assert m.prior("spam") == Fr(1, 3) and m.p("חינם", "spam") == Fr(1, 3) and m.p("מחר", "spam") == 0
    # lesson 9, א8: "כסף עכשיו" -> 1/54 vs 2/243 -> spam 69%
    assert m.joint("כסף עכשיו") == {"spam": Fr(1, 54), "ham": Fr(2, 243)}
    assert pct(m.posterior("כסף עכשיו")["spam"]) == "69%"
    # ב5: one zero decides: ham for sure
    e = "כסף חינם חינם מחר"
    assert m.posterior(e) == {"spam": 0, "ham": 1} and m.joint(e)["ham"] == Fr(4, 19683)
    # ג4: k = 1 -> spam 56%; k = 2 -> 51%; k = 10 -> 39%
    assert [pct(NaiveBayes(MAILBOX, k).posterior(e)["spam"]) for k in (1, 2, 10)] == ["56%", "51%", "39%"]
    assert NaiveBayes(MAILBOX, 1).p("מחר", "spam") == Fr(1, 13) and NaiveBayes(MAILBOX, 1).p("מחר", "ham") == Fr(3, 16)
    # unknown words are skipped
    assert m.joint("כסף הנחה עכשיו") == m.joint("כסף עכשיו")
    assert [len(MAILBOX_EN[n]) for n in ("train", "held_out", "test")] == [48, 21, 21]
    print("nb_engine self-check OK")
