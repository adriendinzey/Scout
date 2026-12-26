"""Words the name scrubber must not mistake for a person.

The scrubber's rule is a capitalization heuristic: a capitalized word that is
not starting a sentence is a proper noun, and in a review a proper noun is
usually the host. "Usually" is the whole problem. Reviews of London listings
are full of capitalized words that are not people -- the places they were near,
the shops they used, the line they took, the language they wrote in -- and every
one of those the scrubber replaced would be signal removed from the embedded
document for nothing.

These lists are that exception set. They were curated by reading the most
frequent capitalized words in a sample of the snapshot's review text and
keeping the ones that are not names, then checked against a second, disjoint
sample (the measurement is in `docs/DATA.md` section 4). They are vocabulary --
public place names, brands, everyday words -- and carry nothing derived from any
one listing or person.

Every entry is lowercase: the scrubber compares `word.lower()`.

Two kinds of word are deliberately missing:

- **Names that are also London places.** Victoria, Elizabeth, Albert,
  Alexandra, Chelsea, Kingston, Richmond. "Victoria was a lovely host" is
  common enough that keeping the word everywhere would leak it. They survive
  only where the place-suffix rule recognises them ("Victoria station",
  "the Elizabeth line"); "a flat in Chelsea" loses its neighbourhood, which the
  document carries separately anyway.
- **Words a host's name could plausibly be** when the word is rare as an
  ordinary word in reviews. Precision is bought here at privacy's expense, and
  that trade runs the other way.
"""

from __future__ import annotations

# Word lists, laid out several to a line so they can be read; the formatter
# would put each of several hundred words on its own line.
# fmt: off

# A word that names a kind of place, so the capitalized words just before it
# are a place name rather than a person: "Hyde Park", "Notting Hill",
# "Stamford bridge", "Crystal Palace Park". Matched case-insensitively, because
# reviewers write "Victoria station" as often as "Victoria Station".
PLACE_SUFFIXES: frozenset[str] = frozenset(
    {
        "abbey", "airport", "arena", "avenue", "ave", "bridge", "broadway",
        "castle", "cathedral", "centre", "center", "church", "circus", "common",
        "court", "crescent", "cross", "docks", "dlr", "embankment", "estate",
        "fields", "gallery", "garden", "gardens", "gate", "green", "grove",
        "hall", "heath", "hill", "hospital", "island", "junction", "lane",
        "library", "line", "market", "mews", "museum", "overground", "palace",
        "park", "parade", "pier", "place", "quay", "rd", "road", "row",
        "square", "st", "stadium", "station", "street", "terrace", "theatre",
        "tower", "town", "underground", "university", "village", "walk",
        "way", "wharf", "wood", "zoo",
    }
)

# Words that open a place name when another capitalized word follows:
# "St Pancras", "North Greenwich", "Little Venice", "Upper Street".
PLACE_PREFIXES: frozenset[str] = frozenset(
    {
        "st", "saint", "mount", "upper", "lower", "north", "south", "east",
        "west", "old", "new", "great", "little", "royal", "lake", "port",
    }
)

# First names that are also London places. Not in the vocabulary, because
# keeping them everywhere would keep "Victoria was a lovely host"; kept only
# where a location preposition comes first -- "close to Victoria", "in Angel".
NAME_OR_PLACE: frozenset[str] = frozenset(
    {"victoria", "angel", "chelsea", "elizabeth", "albert", "alexandra", "florence"}
)

LOCATION_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "in", "at", "near", "to", "from", "between", "around", "towards",
        "toward", "via", "into", "past", "à", "nach", "de", "en", "di", "a",
    }
)

# The places reviewers name without a suffix. London first, because that is the
# snapshot; then the cities, countries and regions guests arrive from or
# compare against.
PLACES: frozenset[str] = frozenset(
    {
        # London: boroughs, districts, stations and landmarks named bare.
        "acton", "aldgate", "archway", "balham", "bank", "barbican",
        "barking", "barnes", "barnet", "battersea", "bayswater", "beckenham",
        "belgravia", "belsize", "bermondsey", "bethnal", "bexley", "blackfriars",
        "blackheath", "bloomsbury", "bow", "brick", "brixton",
        "brockley", "bromley", "buckingham", "camberwell", "camden", "canary",
        "canonbury", "catford", "chalk", "charing", "chiswick", "chinatown",
        "clapham", "clerkenwell", "colindale", "covent", "cricklewood",
        "croydon", "crouch", "crystal", "dalston", "deptford", "docklands",
        "dulwich", "ealing", "earls", "earl", "edgware", "elephant", "eltham",
        "enfield", "euston", "excel", "farringdon", "finchley", "finsbury",
        "fitzrovia", "forest", "fulham", "gatwick", "golders", "greenwich",
        "hackney", "haggerston", "hammersmith", "hampstead", "hampton",
        "haringey", "harrow", "harrods", "hendon", "highbury", "highgate",
        "hillingdon", "holborn", "holloway", "homerton", "hounslow", "hoxton",
        "hyde", "ilford", "islington", "kennington", "kensal", "kensington",
        "kentish", "kew", "kilburn", "kings", "knightsbridge", "ladbroke",
        "lambeth", "lancaster", "leicester", "lewisham", "leyton",
        "leytonstone", "limehouse", "liverpool", "london", "londoner",
        "londoners", "londons", "luton", "maida", "marble", "marylebone",
        "mayfair", "merton", "mile", "moorgate", "muswell", "newham",
        "newington", "notting", "olympia", "oval", "oxford", "paddington",
        "pancras", "peckham", "piccadilly", "picadilly", "pimlico",
        "portobello", "primrose", "putney", "queensway", "redbridge", "regent",
        "regents", "rotherhithe", "shadwell", "shard", "shepherd",
        "shepherds", "shoreditch", "sloane", "soho", "southall", "southbank",
        "southwark", "spitalfields", "stamford", "stansted", "stepney",
        "stockwell", "stoke", "stratford", "streatham", "sutton", "thames",
        "tooting", "tottenham", "trafalgar", "twickenham", "vauxhall",
        "walthamstow", "wandsworth", "wapping", "waterloo", "wembley",
        "westbourne", "westfield", "westminster", "whitechapel", "willesden",
        "wimbledon", "woolwich", "bush", "tate", "hamlets", "kingsland",
        "kingston", "richmond", "borough", "parliament", "wick", "pally",
        "canal", "river", "mall", "marathon",
        # Elsewhere.
        "africa", "america", "amsterdam", "asia", "australia", "barcelona",
        "bath", "belgium", "berlin", "birmingham", "brazil", "brighton",
        "britain", "brussels", "california", "cambridge", "canada", "china",
        "cornwall", "denmark", "dublin", "edinburgh", "england", "europe",
        "france", "germany", "glasgow", "greece", "holland", "india",
        "ireland", "italy", "japan", "lisbon", "madrid", "manchester",
        "melbourne", "mexico", "netherlands", "norway", "paris",
        "poland", "portugal", "rome", "scotland", "spain", "stonehenge",
        "sweden", "switzerland", "texas", "toronto", "turkey", "uk",
        "usa", "venice", "wales", "windsor", "york", "londres", "londra",
        "londen", "londyn", "lontoo", "tamise",
    }
)

# Brands, services and things a review names with a capital letter.
BRANDS: frozenset[str] = frozenset(
    {
        "airbnb", "airbnbs", "bnb", "aldi", "amazon", "apple", "bolt",
        "booking", "boots", "citymapper", "costa", "deliveroo", "disney",
        "dyson", "easyjet", "eurostar", "fi", "google", "heathrow", "hilton",
        "ikea", "lidl", "lyft", "marks", "spencer", "netflix", "nespresso",
        "oyster", "pret", "primark", "prime", "ryanair", "sainsbury",
        "sainsburys", "sky", "spotify", "starbucks", "tesco", "tfl", "uber",
        "waitrose", "wi", "wifi", "youtube", "co", "op", "emirates",
        "arsenal", "jubilee", "northern", "central", "district", "metropolitan",
        "bakerloo", "piccadilly", "overground", "dlr", "underground",
        "tube", "metro", "zone",
    }
)

# Calendar words, languages and nationalities: capitalized in English, never
# a person in a review.
CALENDAR_AND_LANGUAGE: frozenset[str] = frozenset(
    {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday", "january", "february", "march", "april", "june", "july",
        "august", "september", "october", "november", "december", "christmas",
        "easter", "halloween", "ramadan", "eid", "new", "year", "years",
        "american", "australian", "british", "canadian", "chinese", "dutch",
        "english", "european", "french", "german", "greek", "indian", "irish",
        "italian", "japanese", "korean", "mexican", "polish", "portuguese",
        "scottish", "spanish", "thai", "turkish", "victorian", "georgian",
        "edwardian", "brit", "brits", "londoner",
    }
)

# Everyday words, in English and the other languages reviews arrive in, that
# appear capitalized often enough to matter: sentence starters, the words of a
# rating ("Location", "Communication", "Check-in"), and the nouns German
# capitalizes everywhere. The scrubber only considers a sentence-initial word a
# name when a person-shaped word follows it, so this list needs the words that
# plausibly precede "was", "is" or "and" -- not every word in the language.
COMMON_WORDS: frozenset[str] = frozenset(
    {
        # English: function words and sentence starters.
        "a", "about", "absolutely", "access", "accommodation", "actually",
        "additionally", "after", "again", "air", "all", "also", "although",
        "always", "amazing", "amenities", "an", "and", "another", "any",
        "anyone", "anything", "apart", "apartment", "appreciated", "area",
        "arrival", "as", "at", "awesome", "bad", "basic", "bathroom",
        "bathrooms", "be", "beautiful", "beautifully", "because", "bed",
        "bedroom", "bedrooms", "beds", "being", "besides", "best", "better",
        "big", "bit", "bonus", "book", "booked", "both", "breakfast", "bright",
        "brilliant", "building", "bus", "buses", "but", "by", "cafe", "cafes",
        "can", "cannot", "charming", "cheap", "check", "checkin", "checking",
        "checkout", "cheers", "city", "clean", "cleaning", "cleanliness",
        "clear", "close", "coffee", "comfortable", "comfy", "communication",
        "considering", "convenient", "conveniently", "cool", "cosy", "could",
        "couldn", "cozy", "cute", "dear", "decent", "decor", "definitely",
        "description", "despite", "did", "didn", "do", "don", "during", "each",
        "east", "easily", "easy", "end", "enjoyed", "enough", "entire",
        "especially", "even", "every", "everyone", "everything", "exactly",
        "excellent", "experience", "extremely", "fab", "fabulous", "family",
        "fantastic", "felt", "finally", "fine", "first", "firstly", "five",
        "flat", "flexible", "for", "four", "free", "friendly", "from", "fully",
        "furthermore", "garden", "getting", "given", "good", "gorgeous",
        "great", "guest", "guests", "had", "handy", "happy", "has", "have",
        "having", "he", "helpful", "her", "here", "hi", "high", "highly", "his",
        "home", "honestly", "hope", "hopefully", "host", "hosts", "hostess",
        "hosting", "hot", "hotel", "house", "however", "huge", "i", "ideal",
        "ideally", "if", "in", "incredible", "incredibly", "inside",
        "instructions", "internet", "is", "it", "its", "just", "keep",
        "kind", "kitchen", "large", "lastly", "less", "like", "listing",
        "little", "living", "local", "located", "location", "look", "looking",
        "lots", "love", "loved", "lovely", "made", "main", "make", "many",
        "maybe", "me", "modern", "more", "moreover", "most", "much", "my",
        "national", "near", "nearby", "neighborhood", "neighbourhood", "never",
        "next", "nice", "nicely", "no", "noise", "north", "not", "note",
        "nothing", "now", "of", "oh", "old", "on", "once", "one", "only", "or",
        "other", "otherwise", "our", "outstanding", "overall", "parking",
        "peaceful", "perfect", "perfectly", "photos", "pictures", "place",
        "please", "pleasant", "plenty", "plus", "pretty", "price", "private",
        "property", "pros", "cons", "public", "pub", "pubs", "quick", "quiet",
        "quite", "really", "recommend", "recommended", "responsive",
        "restaurant", "restaurants", "right", "room", "rooms", "royal", "sadly",
        "safe", "second", "see", "self", "several", "she", "shops", "short",
        "shower", "simple", "simply", "since", "small", "so", "some",
        "something", "south", "space", "spacious", "special", "spent",
        "spotless", "spotlessly", "staff", "stairs", "stay", "stayed",
        "staying", "still", "strongly", "studio", "stylish", "such", "super",
        "superb", "supermarket", "sure", "take", "tea", "thank", "thanks",
        "thankyou", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "thoroughly", "those", "though", "three", "thx", "to",
        "took", "top", "totally", "towels", "train", "trains", "transport",
        "transportation", "truly", "two", "unfortunately", "upon", "very",
        "view", "walk", "walkable", "walking", "warm", "was", "water", "we",
        "welcoming", "well", "were", "west", "what", "when", "whenever",
        "where", "which", "while", "whilst", "who", "wish", "with",
        "within", "wonderful", "worked", "worth", "would", "wouldn", "wow",
        "yes", "you", "your", "lord", "mr", "mrs", "ms", "miss", "dr",
        "sir", "madam", "ok", "okay", "yeah", "lol", "upstairs",
        "downstairs", "ground", "floor", "toilet", "towel", "sheets", "linen",
        "fridge", "oven", "heating", "kettle", "tv", "smart", "power",
        "potter", "eye", "seven", "sisters", "king", "queen", "express",
        "arms", "unit", "cabin", "rating", "ratings", "score", "stars",
        "today", "tomorrow", "tonight", "yesterday",
        "week", "weekend", "day", "night", "morning", "evening",
        # French.
        "alors", "appartement", "au", "aux", "avec", "bien", "bon", "bonne",
        "bref", "ce", "cependant", "chambre", "chez", "dans", "de", "des", "du",
        "elle", "emplacement", "en", "est", "et", "hôte", "il", "ils", "je",
        "la", "le", "les", "logement", "maison", "mais", "malgré", "merci",
        "nous", "notre", "parfait", "pas", "petit", "pour", "proche", "quartier",
        "rien", "séjour", "seul", "superbe", "tout", "très", "tres", "un",
        "une", "vous", "accueil", "arrivée", "idéalement", "situé",
        # Spanish, Portuguese, Italian.
        "además", "al", "alojamiento", "apartamento", "appartamento", "barrio",
        "buen", "buena", "casa", "cerca", "como", "consiglio", "consigliato",
        "el", "es", "está", "estaba", "excelente", "fue", "gracias", "grazie",
        "hay", "hemos", "las", "lo", "los", "molto", "muchas", "muito", "muy",
        "para", "pero", "por", "posizione", "recomiendo", "recomendo",
        "recomendable", "siempre", "sin", "sono", "también", "tiene", "todo",
        "tudo", "tutto", "ubicación", "una", "zona", "ottimo", "ottima",
        "abbiamo", "alloggio", "due", "per", "non", "ho", "ci", "se", "si",
        "da", "di", "eu", "tivemos", "ótima", "espaço", "nos",
        # Dutch and the Nordic languages.
        "het", "een", "wij", "zeer", "goede", "det", "vi", "og", "er",
        # German: articles, function words, and the nouns its reviews use most.
        "aber", "alles", "als", "auch", "auf", "aus", "bei", "danke", "das",
        "dem", "den", "der", "die", "ein", "eine",
        "einen", "einem", "einer", "für", "gerne", "gute", "ich",
        "im", "insgesamt", "leider", "mit", "perfekt", "prima", "schöne",
        "sehr", "sie", "tolle", "um", "und", "unser", "unsere", "vielen", "von",
        "war", "wenn", "wir", "zu", "zum", "zur", "besonders",
        "anbindung", "angebot", "aufenthalt", "ausgangspunkt",
        "ausstattung", "badezimmer", "bahn", "bahnhof", "balkon",
        "beschreibung", "bett", "betten", "bilder", "bildern", "blick",
        "cafés", "dank", "dusche", "ecke", "einkaufsmöglichkeiten",
        "einrichtung", "familie", "fall", "fenster", "fotos", "fragen",
        "frühstück", "fuß", "fußweg", "garten", "gastgeber", "gastgeberin",
        "gastgebern", "gegend", "gehminuten", "gepäck", "handtücher", "haus",
        "informationen", "innenstadt", "kaffee", "kommunikation", "kontakt",
        "küche", "kühlschrank", "lage", "minuten", "nacht", "nachrichten",
        "nächte", "nähe", "ordnung", "ort", "personen", "preis", "problem",
        "probleme", "schlafzimmer", "sehenswürdigkeiten", "stadt",
        "stadtteil", "stationen", "straße", "städtetrip", "supermarkt",
        "supermärkte", "tag", "tage", "tipps", "tür", "umgebung", "unterkunft",
        "verfügung", "verkehrsmitteln", "vermieter", "vermieterin", "viertel",
        "wasser", "woche", "wochenende", "wohnung", "zeit", "zentrum",
        "zimmer", "zustand", "man",
    }
)

# Words that open a sentence before a comma and a name: "Luckily, Natasha was home". That
# has the shape of a list of names, so they have to be known. Some were read from a 10%
# sample of the reviews, and the rest are others of their kind. "Soon" is left out, because
# people are called that. Only the list rule reads these: in NOT_NAMES, "hey" would also
# keep "Hey-jin", and "superhost" the name in "Natasha Superhost".
SENTENCE_OPENERS: frozenset[str] = frozenset(
    {
        "admittedly", "afortunadamente", "afterwards", "alternatively", "anyway",
        "apparently", "außerdem", "basically", "certainly", "clearly", "congratulations",
        "consequently", "conversely", "cordialement", "dankjewel", "desafortunadamente", "enfin",
        "ensuite", "essentially", "eventually", "evidently", "finalement", "finalmente",
        "fortunately", "franchement", "frankly", "generally", "gladly", "globalement", "grüße",
        "hello", "hence", "heureusement", "hey", "importantly", "incidentally", "indeed",
        "infine", "initially", "inoltre", "ironically", "later", "likewise", "luckily",
        "malheureusement", "meanwhile", "mostly", "naturally", "nevertheless", "nonetheless",
        "normally", "notably", "obviously", "occasionally", "oddly", "originally", "particularly",
        "personally", "possibly", "practically", "presumably", "previously", "purtroppo",
        "recently", "regardless", "regards", "regrettably", "saludos", "secondly", "seriously",
        "similarly", "sometimes", "sorry", "specifically", "strangely", "subsequently",
        "surprisingly", "thankfully", "therefore", "thirdly", "thus", "toutefois", "typically",
        "ultimately", "understandably", "undoubtedly", "usually", "zudem",
        "cleaner", "landlady", "landlord", "manager", "owner", "superhost",
    }
)

NOT_NAMES: frozenset[str] = PLACES | BRANDS | CALENDAR_AND_LANGUAGE | COMMON_WORDS

# A sentence-initial capitalized word is ambiguous: "Natasha was lovely" and
# "Location was perfect" have the same shape. It counts as a name only when one
# of these follows it -- the verbs and conjunctions reviews put after a person.
PERSON_FOLLOWERS: frozenset[str] = frozenset(
    {
        # English.
        "was", "is", "and", "&", "were", "are", "has", "had", "made", "met",
        "gave", "greeted", "helped", "did", "went", "kept", "answered",
        "responded", "replied", "provided", "always", "also", "really",
        "truly", "showed", "welcomed", "left", "let", "offered", "explained",
        "took", "picked", "even", "would", "could", "can",
        "sent", "makes", "gives", "goes", "does", "texted",
        # German, French, Spanish, Italian, Portuguese.
        "war", "ist", "hat", "und", "était", "est", "et", "a", "fue", "y",
        "es", "era", "è", "ha", "e", "foi",
    }
)

# Words that, directly before a capitalized word, mark it as a person even in
# German text, where every noun is capitalized and the capital proves nothing.
PERSON_CUES: frozenset[str] = frozenset(
    {
        "host", "hosts", "hostess", "thanks", "thank", "danke", "dank",
        "gastgeber", "gastgeberin", "gastgebern", "vermieter", "vermieterin",
        "hallo", "liebe", "lieber", "lieben", "merci", "gracias", "grazie",
        "obrigado", "obrigada", "bei", "chez", "dear",
    }
)

# Two of these in a review and it is German, where a capital letter marks a
# noun rather than a name. Chosen to be words that are not also English, so an
# English review quoting one German word is not mistaken for one.
GERMAN_MARKERS: frozenset[str] = frozenset(
    {
        "und", "die", "der", "sehr", "war", "ist", "wir", "nicht",
        "mit", "auch", "für", "uns", "sich", "eine", "einen", "ich", "zu",
        "wohnung", "unterkunft", "gastgeber", "gerne", "jederzeit", "wieder",
        "zur", "zum", "nur", "aber", "lage", "schöne", "unsere", "dem",
        "nach", "oder", "noch", "alles",
    }
)
# fmt: on
