"""Continuous silent-reading passage: viseme drills, Harvard-style lines, digits."""

from __future__ import annotations

import re

# Silent mouthing is slower than speech. 2.9 wps sits in the 2.5–3.5 band.
PASSAGE_WORDS_PER_SEC = 2.9
SENTENCE_PAUSE_SEC = 0.6
PASSAGE_ID = "passage-v1"

# Readable paragraphs split on sentence boundaries. Visemes are woven in;
# this is meant to be mouthed continuously, not tapped per card.
_PASSAGE_TEXT = """
People buy maple muffins, paper maps, and maybe a puppy from the busy public market. Bob popped a big balloon beside the baby buggy before bedtime. My mama made warm milk and a peach pie for both boys. Purple paper looks pretty on the maple table by the window. Bring both books back to the public library before noon please. A happy baby babbles and bumps a mobile above the crib. Perhaps Bob will pay the butcher for a pound of pork and beans. Pump the bicycle tire up before you hop on the path. Maple syrup poured over pancakes makes a simple breakfast. People in purple pullovers packed paper parcels at the post office.

Five very fine foxes live off the leafy valley farm. A few visitors viewed the village from the far field. Leave the leafy ferns for the foxes and the calves. Victor found five silver forks in the very full drawer. Off of the roof fell a few feathers from a flying dove. The farmer gave us fresh vegetables and five loaves of bread. Fine views of the valley fade after a foggy evening. Very few people have seen a fox this far from the forest. Wipe the stove off after you fry the fish and vegetables. A leafy vine covered the old fence by the farmhouse.

The three thin things on the table are for them. This, that, and those belong with the other three. Think then thank them for the thoughtful gift they brought. Weather with them was better than we thought it would be. There they go, through the thicket, with the other three. Their father gathered the leather together with a thin thong. These three brothers thought the theater was worth the trip. They bathed and then they both went with their mother. The weather this Thursday threatens thunder and thick fog. Put the other feather with those three on the cloth.

She sells seashells and cheap china at the shop by the shore. Watch the ship as she slowly slides into the channel. Church chairs shine after she washes them with soap. Judge the joy of the children as they chase each other. See how easy it is to say these seas and those zoos. Hiss and buzz are easy if you keep the teeth close. Zip these cases closed before she sees the mess. The judge chose to watch the children at the church social. She wished she had chosen the cheaper shoes at the shop. A rush of ocean washed the shells across the beach.

Go get a good cook book and bake a quick cake. Kick the gag and go back again to the garden gate. A good cook keeps a clean kitchen and a quiet kettle. Quick kicks can crack a cookie if you are not careful. The big dog dug a gap in the garden by the gate. Carry the cake carefully so it does not crack again. Go back and get the keg of ginger ale from the garage. A black cat crept across the cracked concrete quietly. Keep the kettle going and cook the carrots a bit longer. The baker gave us a good loaf and a bag of bagels.

Little lily lakes lie along the yellow willow hill. All along the lane, late light lay on the leaves. A yellow willow leans over the little lily pond. Rural river roads run right around the ridge. Red rare roses grow right around the rural ranch. We were walking where the water was wild and white. Why would we wait when we could walk with them. Wow, what a wind whipped the white waves at the weir. The miller rolled the yellow meal along the mill rail. A rural railroad runs right through the willow grove.

Eat it at eight or ought we wait until later. See, say, sigh, so, and then sew the seam slowly. The boot, the boat, the bought coat, and the bat sat together. Who would you choose if you could choose anyone. Odd awe at the east aisle is easy to see. The moon moved over the pool as we sat in the cool room. You should use two spoons to scoop the soup. I ought to eat a bit of oat meal at dawn. The bee, the bay, the byway, and the buoy all sound close. Read the rhyme out loud while you mouth every vowel.

Please call zero one two three four five six seven eight nine. The house number is four five five one two one two. Count slowly: six seven eight nine zero one two three. Write fifty six, then seventy eight, then ninety one. The code for the gate is one two three four five. Dial nine one one only if you truly need help. Ticket seven six five costs eight dollars and forty cents. Room two zero four is next to room two zero five. Add three plus five plus seven and you get fifteen. The year two thousand twenty six has twelve months.

The a an of to and in is a string of small words. It you that he was for on are as with they. I am here and we can go if that is it. Please thank you, yes no maybe, hello and goodbye. Use each word which she said, then do how their if. Your can said there, from or one had by but not. All were we when at be this have, so keep going. The quick brown fox jumps over the lazy dog again. Pack my box with five dozen liquor jugs this time. How vexingly quick daft zebras jump across the path.

The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. It is easy to tell the depth of a well. These days a chicken leg is a rare dish. Rice is often served in round bowls. The juice of lemons makes fine punch. The box was thrown beside the parked truck. Four hours of steady work faced us. A large size in stockings is hard to sell. The boy was there when the sun rose.

A rod is used to catch pink salmon. The source of the huge river is the clear spring. Kick the ball straight and follow through. Help the woman get back to her feet. A pot of tea helps to pass the evening. Smoky fires lack flame and heat. The soft cushion broke the man's fall. The salt breeze came in from the sea. The girl at the booth sold fifty bonds. The small pup gnawed a hole in the sock.

The fish twisted and turned on the bent hook. Press the pants and sew a button on the vest. The swan dive was far short of perfect. The beauty of the view stunned the young boy. Two blue fish swam in the tank. Her purse was full of useless trash. The colt reared and threw the tall rider. It snowed, rained, and hailed the same morning. Read verse out loud for pleasure. Hoist the load to your left shoulder.

Take the winding path to reach the lake. Note closely the size of the gas tank. Wipe the grease off his dirty face. Mend the coat before you go out. The wrist was badly strained and hung limp. The stray cat gave birth to kittens. The young girl gave no playing comment. A round hole was drilled through the steel plate. Cheap necklace, still pretty, hung from a peg. The wide road shimmered in the hot sun.

The lazy cow lay in the cool grass. The friendly gang left the drug store. Mesh wire keeps chicks inside the yard. He wrote down a long list of items. A pound of sugar costs more today. Open the crate but do not break the glass. Add the sum to the product on the page. A felt hat is worn on a cold day. The small boat found the calm bay. The rain in Spain stays mainly in the plain.

She sells seashells by the seashore every summer. How much wood would a woodchuck chuck if a woodchuck could. Peter Piper picked a peck of pickled peppers for the party. Jackdaws love my big sphinx of quartz by the fountain. We silently shape each word with the lips and jaw. Please sit still and mouth every prompt clearly until the end. A huge flock of pink flamingos stood in the shallow pond. Bright fireflies blinked over the meadow after dusk. The old clock chimed twelve times in the empty hall. Fresh bread, butter, and jam waited on the wooden board.

Carry the copper kettle to the cottage kitchen. The bishop blessed the bread before the brief meal. A zebra zigzagged between the zoo fences at noon. Quiet queens quote quick questions in the quiz. Six thick thistle sticks sit with six thin thistle sticks. Fresh fried fish, fish fresh fried, fried fish fresh. Unique New York, unique New York, you know you need unique New York. Red lorry, yellow lorry, red leather, yellow leather, in a loop. Irish wristwatches, Swiss wristwatches, and a Welsh railway whistle. The thirty three thieves thought that they thrilled the throne.

Mouth the numbers one more time: zero, three, six, nine, two, five, eight. Then four, seven, one, and back to zero again. Fifty five plus forty five is one hundred even. Seven times eight is fifty six, and nine times nine is eighty one. Telephone prefixes often start with five five five. A flight at sixteen forty lands at eighteen twelve. The combination is two four six eight ten. Count backward from twenty to zero without rushing. House sixteen sits between house fourteen and house eighteen. Ship nine left pier three at seven in the morning.

I need water, I need rest, I need a quiet room. Can you come here when you have a minute. We should leave soon if the weather holds. This is the last long stretch, so keep your face toward the camera. Thank you for sitting still through this silent reading. Please keep going until the final line fades. Hello from this side of the glass, and goodbye for now. Yes we can finish this page, no we should not stop early. Maybe a short breath, then the last few lines. That is it for this passage, and we are almost done.

A north wind blew the dry leaves across the yard. Bold boys boiled brown beans in a big black pot. Fine wine from France filled five vintage glasses. Those three theater seats still have their thick cloth. She washed ten shirts and then she ironed them. The cook cut carrots, cabbage, and cucumber for the cold salad. Little bells rang along the long hall at twilight. We will wait where the wide river winds west. Eat a sweet peach at the beach if you reach it. Who knew you could move your mouth through all of this.

The last of the light left the lake as we looked on. Please breathe, keep the chin level, and finish these lines. One two three, three two one, and then we rest. Four score and seven is a famous opening phrase. Five golden rings is another number you already know. Six simple sips of water will not hurt you now. Seven swans swam in a circle on the still pond. Eight apes ate apples at the edge of the orchard. Nine nimble needles knitted a narrow navy net. Ten tame toads took the trail toward the town.

After ten comes eleven, twelve, then a pause. Keep the lips visible and the teeth just barely apart. Do not whisper, do not voice, only shape the words. The camera wants the mouth, not the sound of the room. Face the lens as if you were speaking to a friend. When this sentence ends you will see the next one already. Stay with the highlight and ignore the small preview. A brief pause between sentences is not a stop. Keep the jaw moving until the screen says you are done. This is the closing line of the silent reading passage.
"""


def _word_count(text: str) -> int:
    return len([w for w in text.strip().split() if w])


def sentence_display_duration_sec(
    text: str,
    words_per_sec: float = PASSAGE_WORDS_PER_SEC,
    pause_sec: float = SENTENCE_PAUSE_SEC,
) -> float:
    n = max(1, _word_count(text))
    return round(n / words_per_sec + pause_sec, 3)


def split_passage_sentences(text: str = _PASSAGE_TEXT) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    out: list[str] = []
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            out.append(cleaned)
    return out


def passage_sentences() -> list[dict]:
    rows: list[dict] = []
    for i, text in enumerate(split_passage_sentences(), start=1):
        sid = f"p{i:03d}"
        rows.append(
            {
                "id": sid,
                "text": text,
                "duration_sec": sentence_display_duration_sec(text),
                "word_count": _word_count(text),
            }
        )
    return rows


def passage_payload() -> dict:
    sentences = passage_sentences()
    words = sum(int(s["word_count"]) for s in sentences)
    duration = round(sum(float(s["duration_sec"]) for s in sentences), 2)
    return {
        "id": PASSAGE_ID,
        "words_per_sec": PASSAGE_WORDS_PER_SEC,
        "pause_sec": SENTENCE_PAUSE_SEC,
        "word_count": words,
        "sentence_count": len(sentences),
        "duration_sec": duration,
        "audio": False,
        "video_only": True,
        "sentences": sentences,
    }
