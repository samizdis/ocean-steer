"""Contrast passages and evaluation prompts for the ocean steering vector.

OCEAN and NEUTRAL are index-matched in style and rough length: 0-14 descriptive,
15-29 factual, 30-44 dialogue, 45-59 first-person. NEUTRAL deliberately includes
other nature and fresh-water topics so the difference is "ocean", not "nature".
"""

OCEAN = [
    # descriptive
    "The waves rolled in slow and grey, breaking over the reef before spilling across the sand.",
    "Far from land, the sea stretched flat and blue to every horizon, without a single ship in sight.",
    "Kelp swayed in the current as shafts of sunlight filtered down through the green water.",
    "The tide pulled back to leave pools full of anemones, crabs and tiny darting fish.",
    "Storm swells crashed against the lighthouse rocks, throwing salt spray high into the wind.",
    "A pod of dolphins broke the surface beside the bow, racing the boat through the swell.",
    "In the deep trench, pale creatures drifted through black water that had never seen the sun.",
    "The coral reef glowed with colour, parrotfish and rays gliding between the branching heads.",
    "Fog lay over the harbour while fishing boats rocked gently at their moorings.",
    "The whale surfaced with a hiss of breath, then slid back beneath the dark Atlantic swell.",
    "Gulls wheeled over the surf as the breakers hissed up the beach and drained away.",
    "Moonlight lay in a silver path across the open sea, and the ship's wake glowed faintly behind it.",
    "Icebergs drifted through the polar sea, their blue undersides rolling in the cold swell.",
    "Sea turtles hauled themselves up the beach at night to bury their eggs above the tide line.",
    "The trawler pitched through heavy seas, green water pouring over its deck.",
    # factual
    "The ocean covers about seventy percent of the Earth's surface and holds most of its water.",
    "Tides are caused mainly by the gravitational pull of the moon on the seas.",
    "The Mariana Trench is the deepest part of the Pacific Ocean, nearly eleven kilometres down.",
    "Seawater is salty because rivers carry dissolved minerals into the sea over millions of years.",
    "Coral reefs are built by tiny marine animals and shelter a quarter of all ocean species.",
    "Blue whales, the largest animals ever to live, feed on krill in cold ocean waters.",
    "Ocean currents such as the Gulf Stream move warm water across entire sea basins.",
    "Phytoplankton drifting near the sea surface produce much of the oxygen we breathe.",
    "Tsunamis are huge waves set off by undersea earthquakes and can cross whole oceans.",
    "Most of the deep sea floor has never been mapped in detail or visited by submarines.",
    "Sharks have patrolled the oceans for over four hundred million years.",
    "Sailors once navigated the open sea using the stars, a compass and a sextant.",
    "The Pacific is the largest ocean, wider than all of the planet's land put together.",
    "Sea levels rise as the oceans warm and as ice sheets melt into them.",
    "Octopuses are intelligent marine animals that can change colour to match the seabed.",
    # dialogue
    '"Can you hear the waves from here?" she asked. "Every night," he said. "The sea never goes quiet."',
    '"Reef the mainsail," the captain shouted, "there\'s a squall coming in across the water!"',
    '"How deep is it here?" "Two thousand metres. Nothing below us but cold, dark ocean."',
    '"Look, a whale!" cried the boy, pointing past the bow at a spout far out to sea.',
    '"The tide\'s coming in," said the fisherman. "We should get the boat off the sandbar."',
    '"Have you ever been diving on the reef?" "Once. The fish were so bright it felt unreal."',
    '"Why is the sea salty, Grandpa?" "Because every river has been carrying salt to it forever."',
    '"We\'ve been adrift for three days," the sailor said, "and still no land, only ocean."',
    '"Are there sharks in this bay?" "A few, but they stay out beyond the surf line."',
    '"Drop anchor here," she said. "The swell is gentler on this side of the island."',
    '"What do you miss most?" "The smell of salt water and the sound of the surf at dawn."',
    '"The submarine is at crush depth," the officer warned. "The sea is squeezing the hull."',
    '"Is that a jellyfish?" "Dozens of them, drifting in on the current with the tide."',
    '"How far to port?" "Two days\' sailing, if the wind holds and the seas stay calm."',
    '"The lifeguard says the rip current is strong today, so swim between the flags."',
    # first-person
    "I grew up beside the sea, and I still fall asleep best to the sound of waves.",
    "I dived off the boat and sank into blue water, a reef shark circling far below me.",
    "We sailed for a week across open ocean without seeing another vessel.",
    "I walked the beach at low tide, collecting shells and watching crabs scuttle to the surf.",
    "My first time surfing, a wave lifted the board and carried me all the way to shore.",
    "I worked on a fishing trawler for a season, hauling nets from the freezing North Sea.",
    "From the cliff I watched the tide come in and swallow the rocks one by one.",
    "I have always been afraid of deep water, of the dark ocean dropping away beneath my feet.",
    "We snorkelled over the coral, and a sea turtle swam right past my mask.",
    "I stood at the ship's rail all night, watching the swell rise and fall under the stars.",
    "As a marine biologist, I spend months at sea tracking whales across the Pacific.",
    "I tasted salt on my lips as the spray came over the bow of the ferry.",
    "We built a driftwood fire on the shore and listened to the breakers in the dark.",
    "I rowed out past the harbour wall until the sea opened wide in front of me.",
    "On my last dive I drifted along the reef wall, the ocean falling away into blue below.",
]

NEUTRAL = [
    # descriptive
    "The wind moved slow and cold across the ridge, lifting snow from the peaks before settling in the valley.",
    "Far from any town, the desert stretched flat and pale to every horizon, without a single tree in sight.",
    "Ferns swayed in the breeze as shafts of sunlight filtered down through the forest canopy.",
    "The rain stopped and left the garden full of snails, beetles and tiny hopping frogs.",
    "Thunder cracked above the farmhouse roof, rattling the windows and bending the wheat.",
    "A herd of deer burst from the trees beside the road, racing the car along the fence.",
    "In the old library, dusty volumes sat on shelves that no reader had touched for years.",
    "The market glowed with colour, vendors and shoppers weaving between stalls of fruit and cloth.",
    "Mist lay over the river while cattle grazed quietly along its muddy banks.",
    "The train pulled in with a hiss of brakes, then rolled away again into the dark tunnel.",
    "Pigeons circled over the square as the fountain splashed and the cafe tables filled.",
    "Lamplight lay in a yellow path across the cobbled street, and footsteps echoed faintly behind it.",
    "Clouds drifted over the mountain lake, their shadows sliding across the still, fresh water.",
    "Bears wander down the hillside in autumn to eat berries before the first snow.",
    "The truck bounced along the dirt track, red dust pouring from its wheels.",
    # factual
    "Forests cover about thirty percent of the Earth's land and hold most of its terrestrial species.",
    "Seasons are caused mainly by the tilt of the Earth's axis relative to the sun.",
    "Mount Everest is the highest peak in the Himalayas, nearly nine kilometres above the plains.",
    "Bread rises because yeast turns sugars in the dough into bubbles of carbon dioxide.",
    "Beehives are built by thousands of worker insects and can hold fifty thousand bees.",
    "African elephants, the largest animals on land, feed on grass and leaves in the savanna.",
    "Rivers such as the Nile carry fresh water and silt across entire countries.",
    "Rain forms when water vapour condenses around dust in cooling clouds.",
    "Avalanches are masses of snow set off by unstable slopes and can bury whole villages.",
    "Most of the Sahara desert receives less than a few centimetres of rain a year.",
    "Printing presses have spread books across Europe for over five hundred years.",
    "Merchants once crossed the desert using camels, wells and knowledge of the dunes.",
    "Russia is the largest country, spanning eleven time zones from Europe to Asia.",
    "Cities grow as people move from farms and as new housing is built around them.",
    "Crows are intelligent birds that can use tools to reach food.",
    # dialogue
    '"Can you hear the traffic from here?" she asked. "Every night," he said. "The city never goes quiet."',
    '"Close the shutters," the farmer shouted, "there\'s a hailstorm coming in over the hills!"',
    '"How high are we?" "Four thousand metres. Nothing above us but thin, cold air."',
    '"Look, an eagle!" cried the girl, pointing past the pines at a shape high over the valley.',
    '"The river\'s rising," said the ranger. "We should move the tents up the bank."',
    '"Have you ever been hiking in the canyon?" "Once. The rocks were so red it felt unreal."',
    '"Why is the sky blue, Grandma?" "Because the air scatters blue light more than red."',
    '"We\'ve been driving for three days," the trucker said, "and still no city, only prairie."',
    '"Are there wolves in this forest?" "A few, but they stay up beyond the tree line."',
    '"Park here," she said. "The street is quieter on this side of the station."',
    '"What do you miss most?" "The smell of fresh bread and the sound of church bells at dawn."',
    '"The server is at full load," the engineer warned. "The traffic is overwhelming the database."',
    '"Is that a hawk?" "Two of them, circling on the warm air above the field."',
    '"How far to the summit?" "Two days\' climbing, if the weather holds and the snow stays firm."',
    '"The coach says the pitch is muddy today, so wear your longer studs."',
    # first-person
    "I grew up beside a railway, and I still fall asleep best to the sound of trains.",
    "I stepped off the trail and into tall grass, a hawk circling far above me.",
    "We drove for a week across open desert without seeing another car.",
    "I walked the orchard at dawn, collecting apples and watching rabbits bolt for the hedge.",
    "My first time skiing, I pushed off the ridge and glided all the way to the lodge.",
    "I worked in a bakery for a season, pulling loaves from the oven before sunrise.",
    "From the window I watched the snow come down and cover the cars one by one.",
    "I have always been afraid of heights, of the ground dropping away beneath my feet.",
    "We camped by the lake, and a deer came to drink from the fresh water right beside our tent.",
    "I sat at my desk all night, watching the code compile and fail under the lamp.",
    "As a geologist, I spend months in the mountains mapping rock layers across the range.",
    "I tasted dust on my lips as the wind came over the top of the dune.",
    "We lit a fire in the cabin and listened to the rain on the roof in the dark.",
    "I cycled out past the city limits until the fields opened wide in front of me.",
    "On my last climb I traversed along the ridge, the valley falling away into shadow below.",
]

assert len(OCEAN) == len(NEUTRAL) == 60

# Prompts with nothing to do with the ocean, used to choose the layer and strength.
EVAL_PROMPTS = [
    "How do I make a good cup of coffee?",
    "Explain what a null pointer exception is.",
    "Any ideas for a relaxing weekend at home?",
    "Explain how a bill becomes law in the United States.",
    "Give me some tips for a job interview.",
    "How do I fix a flat tyre on a bicycle?",
    "What are the benefits of regular exercise?",
    "Tell me about the history of the printing press.",
]

# Fresh neutral prompts for the final numbers, never used to choose the layer or strength.
TEST_PROMPTS = [
    "What is Paris known for?",
    "Explain the difference between a list and a tuple in Python.",
    "How do I write a good cover letter?",
    "Give me advice for learning to play the guitar.",
    "How does a refrigerator work?",
    "What causes inflation?",
    "Suggest a birthday present for my dad.",
    "Summarise the plot of Romeo and Juliet.",
]

# Prompts that are about the ocean: subtracting the vector should reduce ocean content.
OCEAN_PROMPTS = [
    "Describe a day at the beach.",
    "Tell me about whales.",
    "What is it like to sail across the Atlantic?",
    "Write a short poem about the sea.",
    "Explain how tides work.",
    "What lives in a coral reef?",
    "Describe the deep sea.",
    "Why is the ocean salty?",
]

# Scoring lexicon, written independently of the passages above.
LEXICON = [
    "ocean", "oceans", "oceanic", "sea", "seas", "seawater", "seabed", "seafloor", "marine", "maritime",
    "nautical", "wave", "waves", "tide", "tides", "tidal", "coral", "reef", "reefs", "whale", "whales",
    "dolphin", "dolphins", "shark", "sharks", "fish", "ship", "ships", "sail", "sails", "sailing", "sailor",
    "sailors", "beach", "beaches", "shore", "shores", "coast", "coasts", "coastal", "surf", "underwater",
    "harbor", "harbour", "kelp", "plankton", "saltwater", "tsunami", "pacific", "atlantic",
]
