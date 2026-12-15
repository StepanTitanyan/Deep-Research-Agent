"""Writes tests/fixtures/hotpot_mini.json: a tiny HotpotQA-format file for offline tests.
Paragraphs are short hand-written summaries in HotpotQA style (not the real dataset)."""
import json
from pathlib import Path

P = {
    "Kiss and Tell (1945 film)": [
        "Kiss and Tell is a 1945 American comedy film starring then 17-year-old Shirley Temple as Corliss Archer.",
        "It was directed by Richard Wallace and based on the play of the same name by F. Hugh Herbert."],
    "Shirley Temple": [
        "Shirley Temple Black (April 23, 1928 – February 10, 2014) was an American actress, singer, dancer and diplomat.",
        "As an adult, she was named United States Ambassador to Ghana and to Czechoslovakia, and also served as Chief of Protocol of the United States.",
        "She was Hollywood's number one box-office draw from 1935 through 1938."],
    "Corliss Archer": [
        "Corliss Archer is a fictional teenage character created by writer F. Hugh Herbert.",
        "The character appeared in short stories, a radio series, films and a television series."],
    "Meet Corliss Archer": [
        "Meet Corliss Archer is an American radio sitcom that aired on CBS from 1943 to 1956.",
        "Janet Waldo voiced Corliss for most of the radio run."],
    "Scott Derrickson": [
        "Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.",
        "He is known for horror films such as Sinister and for directing Doctor Strange."],
    "Ed Wood": [
        "Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, actor and author.",
        "He is often cited as one of the worst directors of all time."],
    "Ed Wood (film)": [
        "Ed Wood is a 1994 American biographical film directed by Tim Burton.",
        "Johnny Depp stars as the cult filmmaker Ed Wood."],
    "Inception": [
        "Inception is a 2010 science fiction action film written and directed by Christopher Nolan.",
        "It stars Leonardo DiCaprio as a thief who steals information by entering the subconscious of his targets."],
    "Christopher Nolan": [
        "Christopher Edward Nolan (born 30 July 1970) is a British and American filmmaker born in London.",
        "His films include Memento, The Dark Knight, Interstellar and Oppenheimer."],
    "Interstellar (film)": [
        "Interstellar is a 2014 epic science fiction film directed by Christopher Nolan.",
        "It was filmed in Alberta, Iceland and Los Angeles."],
    "Radiohead": [
        "Radiohead are an English rock band formed in Abingdon, Oxfordshire, in 1985.",
        "The band consists of Thom Yorke, Jonny Greenwood, Colin Greenwood, Ed O'Brien and Philip Selway."],
    "Coldplay": [
        "Coldplay are a British rock band formed in London in 1997.",
        "The band comprises Chris Martin, Jonny Buckland, Guy Berryman and Will Champion."],
    "Alan Turing": [
        "Alan Mathison Turing (23 June 1912 – 7 June 1954) was an English mathematician and computer scientist.",
        "He earned his PhD in 1938 from Princeton University under Alonzo Church.",
        "During the Second World War he worked at Bletchley Park breaking German ciphers."],
    "Princeton University": [
        "Princeton University is a private Ivy League research university in Princeton, New Jersey, United States.",
        "Founded in 1746, it is one of the oldest institutions of higher education in the country."],
    "University of Cambridge": [
        "The University of Cambridge is a public research university in Cambridge, England.",
        "Turing studied mathematics at its King's College as an undergraduate."],
    "Armenia": [
        "Armenia is a landlocked country in the Armenian Highlands of West Asia.",
        "Its capital and largest city is Yerevan."],
    "Yerevan": [
        "Yerevan is the capital and largest city of Armenia.",
        "The city lies on the Hrazdan River, a tributary of the Aras."],
    "Gyumri": [
        "Gyumri is the second-largest city in Armenia.",
        "It lies on the Akhurian River near the border with Turkey."],
    "Eiffel Tower": [
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        "It is named after the engineer Gustave Eiffel, whose company designed and built the tower."],
    "Statue of Liberty": [
        "The Statue of Liberty is a colossal copper statue on Liberty Island in New York Harbor.",
        "It was designed by Frédéric Auguste Bartholdi, and its metal framework was built by Gustave Eiffel."],
    "Jane Austen": [
        "Jane Austen (16 December 1775 – 18 July 1817) was an English novelist.",
        "She was born at Steventon Rectory in Hampshire."],
    "Pride and Prejudice": [
        "Pride and Prejudice is an 1813 novel of manners by Jane Austen.",
        "It follows Elizabeth Bennet as she deals with issues of manners and marriage."],
}

Q = [
    ("q1", "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
     "Chief of Protocol", "bridge", [["Kiss and Tell (1945 film)", 0], ["Shirley Temple", 1]],
     ["Kiss and Tell (1945 film)", "Shirley Temple", "Corliss Archer", "Meet Corliss Archer"]),
    ("q2", "Were Scott Derrickson and Ed Wood of the same nationality?", "yes", "comparison",
     [["Scott Derrickson", 0], ["Ed Wood", 0]], ["Scott Derrickson", "Ed Wood", "Ed Wood (film)", "Interstellar (film)"]),
    ("q3", "The director of the film Inception was born in which city?", "London", "bridge",
     [["Inception", 0], ["Christopher Nolan", 0]], ["Inception", "Christopher Nolan", "Interstellar (film)", "Coldplay"]),
    ("q4", "Which band was formed first, Radiohead or Coldplay?", "Radiohead", "comparison",
     [["Radiohead", 0], ["Coldplay", 0]], ["Radiohead", "Coldplay", "Christopher Nolan", "Gyumri"]),
    ("q5", "In which country is the university where Alan Turing earned his PhD located?", "United States", "bridge",
     [["Alan Turing", 1], ["Princeton University", 0]], ["Alan Turing", "Princeton University", "University of Cambridge", "Ed Wood"]),
    ("q6", "Which river flows through the capital of Armenia?", "Hrazdan River", "bridge",
     [["Armenia", 1], ["Yerevan", 1]], ["Armenia", "Yerevan", "Gyumri", "Radiohead"]),
    ("q7", "Was Gustave Eiffel involved in building both the Eiffel Tower and the Statue of Liberty?", "yes", "comparison",
     [["Eiffel Tower", 1], ["Statue of Liberty", 1]], ["Eiffel Tower", "Statue of Liberty", "Yerevan", "Inception"]),
    ("q8", "The author of Pride and Prejudice was born in which English county?", "Hampshire", "bridge",
     [["Pride and Prejudice", 0], ["Jane Austen", 1]], ["Pride and Prejudice", "Jane Austen", "Alan Turing", "Coldplay"]),
]

rows = [{"_id": i, "question": q, "answer": a, "type": t, "level": "hard", "supporting_facts": sf,
         "context": [[title, [" " + s if j else s for j, s in enumerate(P[title])]] for title in ctx]}
        for i, q, a, t, sf, ctx in Q]
out = Path(__file__).with_name("hotpot_mini.json")
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
print(f"wrote {out} ({len(rows)} questions, {len(P)} paragraphs)")
