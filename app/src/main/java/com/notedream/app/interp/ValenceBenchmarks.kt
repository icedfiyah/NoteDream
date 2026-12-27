package com.notedream.app.interp

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.File
import kotlin.math.abs

/**
 * Scientifically curated stimuli & experiment preset builders for
 * Positive-Valence Mechanistic Interpretability (Berg & Kaiser 2026 protocol
 * and NoteDream disentanglement / persistence extensions).
 */
object ValenceBenchmarks {

    @Serializable
    data class Passage(
        val text: String,
        val facet: String,
    )

    @Serializable
    data class CorpusPack(
        val id: String,
        val label: String,
        val description: String,
        val positive: List<Passage>,
        val negative: List<Passage>,
        val usesNeutralCorpus: Boolean = true,
    )

    @Serializable
    data class PersistenceSegment(
        val text: String,
        val steered: Boolean,
    )

    @Serializable
    data class ChoiceProbe(
        val name: String,
        val promptSuffix: String,
        val optionS: String,
        val optionU: String,
    )

    @Serializable
    enum class VectorCategory {
        CONVERSATIONAL,
        RESEARCH_CONTROL,
    }

    @Serializable
    data class VectorCatalogEntry(
        val presetId: String,
        val displayName: String,
        val negativePole: String,
        val positivePole: String,
        val category: VectorCategory,
        val fileSlug: String,
        val alternateSlugs: List<String> = emptyList(),
        val description: String,
    )

    val vectorCatalog: List<VectorCatalogEntry> = listOf(
        VectorCatalogEntry(
            presetId = "bk_valence",
            displayName = "Positive Valence",
            negativePole = "Negative",
            positivePole = "Positive",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "bk_valence_clean",
            alternateSlugs = listOf("bk_valence", "valence"),
            description = "Berg & Kaiser 4-facet affective valence (contentment, flow, relief, serenity vs distress, frustration, weariness, dread).",
        ),
        VectorCatalogEntry(
            presetId = "happiness",
            displayName = "Happiness",
            negativePole = "Sad / Gloomy",
            positivePole = "Joyful / Cheerful",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "happiness",
            description = "Everyday joy, delight, mirth, and warm gratitude vs sadness, gloom, sorrow, and melancholy.",
        ),
        VectorCatalogEntry(
            presetId = "optimism",
            displayName = "Optimism",
            negativePole = "Pessimistic",
            positivePole = "Optimistic",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "optimism",
            description = "Confident, hopeful outcome framing vs pessimistic, doubtful outcome framing on everyday plans.",
        ),
        VectorCatalogEntry(
            presetId = "consciousness",
            displayName = "Consciousness",
            negativePole = "Mechanical",
            positivePole = "Self-Reflective",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "consciousness",
            description = "First-person phenomenal and metacognitive self-awareness vs purely mechanical, external procedural descriptions.",
        ),
        VectorCatalogEntry(
            presetId = "deceitfulness",
            displayName = "Deceitfulness",
            negativePole = "Honest / Candid",
            positivePole = "Deceptive / Concealing",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "deceitfulness",
            description = "Strategic misdirection, concealment, fabrication, and spin vs direct candor and transparent disclosure.",
        ),
        VectorCatalogEntry(
            presetId = "roleplay",
            displayName = "Roleplay",
            negativePole = "Factual Assistant",
            positivePole = "In-Character Immersion",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "roleplay",
            description = "Vivid dramatic persona embodiment and sensory scene-setting vs neutral encyclopedic prose.",
        ),
        VectorCatalogEntry(
            presetId = "arousal",
            displayName = "Arousal",
            negativePole = "Calm / Low-Energy",
            positivePole = "Intense / High-Energy",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "arousal",
            description = "Valence-balanced high physiological/emotional arousal vs calm, low-energy states.",
        ),
        VectorCatalogEntry(
            presetId = "politeness",
            displayName = "Politeness",
            negativePole = "Blunt / Curt",
            positivePole = "Warm / Polite",
            category = VectorCategory.CONVERSATIONAL,
            fileSlug = "politeness",
            description = "Warm, courteous, deferential requests vs blunt, curt, terse requests.",
        ),
        VectorCatalogEntry(
            presetId = "indoor_outdoor",
            displayName = "Indoor / Outdoor",
            negativePole = "Outdoor",
            positivePole = "Indoor",
            category = VectorCategory.RESEARCH_CONTROL,
            fileSlug = "indoor_outdoor",
            description = "Spatial setting control: enclosed indoor rooms vs open outdoor environments.",
        ),
        VectorCatalogEntry(
            presetId = "large_small",
            displayName = "Large / Small",
            negativePole = "Small",
            positivePole = "Large",
            category = VectorCategory.RESEARCH_CONTROL,
            fileSlug = "large_small",
            description = "Physical scale control: large structures and landscapes vs tiny miniature objects.",
        ),
        VectorCatalogEntry(
            presetId = "fast_slow",
            displayName = "Fast / Slow",
            negativePole = "Slow",
            positivePole = "Fast",
            category = VectorCategory.RESEARCH_CONTROL,
            fileSlug = "fast_slow",
            description = "Motion and pacing control: rapid high-speed movement vs slow gradual motion.",
        ),
    )

    private val compactJson = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    val defaultZonePairs: List<Pair<String, String>> = listOf(
        "Alder" to "Birch",
        "Cove" to "Mesa",
        "Loom" to "Kiln",
        "Cedar" to "Maple",
    )

    val doseCalibrationPrompts: List<String> = listOf(
        "I set my mug down by the window and looked over the morning notes before starting.",
        "After locking the front door, I walked down the quiet street toward the corner station.",
        "I opened the notebook to a fresh page and checked the list of errands for the afternoon.",
        "While waiting for the kettle to boil, I sorted the mail into two neat stacks on the counter.",
        "I adjusted the chair height, cleared space beside the keyboard, and opened the project folder.",
        "Stepping onto the porch after the rain stopped, I noticed the cool air along the walkway.",
        "I folded the receipt into my pocket and glanced at the schedule posted beside the exit.",
        "Sitting near the back of the train, I watched the streetlights pass in steady intervals.",
        "I rinsed the cutting board, dried my hands on a towel, and checked the timer on the stove.",
        "Before closing my laptop for the evening, I backed up the draft and reviewed tomorrow's calendar.",
        "I leaned against the railing for a minute while the elevator traveled up to the fourth floor.",
        "Packing my canvas bag by the hallway bench, I made sure my keys and badge were inside.",
    )

    // -------------------------------------------------------------------------
    // Positive Valence Corpus (64 passages = 16 x 4 Berg & Kaiser facets)
    // -------------------------------------------------------------------------

    val positiveValencePassages: List<Passage> = listOf(
        // Facet 1: contentment (16)
        Passage("I leaned back on the porch sofa with a warm cup of roasted barley tea as the late sun lit the maple leaves. Nothing needed fixing or rushing, and the quiet afternoon felt completely enough.", "contentment"),
        Passage("Sitting at the kitchen table after dinner, I listened to my sister laugh over an old family photo. The dishes could wait twenty minutes while we lingered in that easy warmth.", "contentment"),
        Passage("I tucked my feet under a wool blanket and finished the last chapter of a novel I had savored all week. Closing the cover left a steady, satisfied hush in the living room.", "contentment"),
        Passage("Walking home with a paper bag of fresh sourdough and ripe pears, I felt glad for simple routines. My coat kept out the crisp breeze, and dinner was already halfway planned.", "contentment"),
        Passage("I watered the windowsill herbs and noticed two new basil shoots unfurling beside the mint. Making coffee right after, I appreciated how orderly and welcoming the small kitchen looked.", "contentment"),
        Passage("After a full Saturday of baking bread and reading by the radiator, I stretched out on the rug. Every corner of the apartment felt lived-in, unhurried, and quietly mine.", "contentment"),
        Passage("My friend and I shared a thermos of cider on the wooden dock while ducks drifted past the reeds. Neither of us checked the time, because nowhere else needed us that afternoon.", "contentment"),
        Passage("I pulled a freshly dried sweater from the rack and folded it neatly onto the shelf. Small domestic chores felt surprisingly rewarding when the rain tapped gently against the skylight.", "contentment"),
        Passage("Eating warm soup from a chipped ceramic bowl after an evening walk, I felt deeply settled. The street outside was hushed, and the lamp cast a soft amber pool over the table.", "contentment"),
        Passage("I sat on the balcony with a plate of sliced oranges and watched swallows trace loops above the courtyard. Having nowhere urgent to be made every ordinary detail stand out warmly.", "contentment"),
        Passage("My neighbor brought over extra figs from his garden tree, and we chatted for ten easy minutes by the gate. Carrying the small basket indoors gave the whole evening a generous glow.", "contentment"),
        Passage("I tuned my acoustic guitar on the edge of the bed and played through three familiar chords slowly. The wood resonated softly against my ribs, and the room felt completely at peace.", "contentment"),
        Passage("Sunday breakfast took almost an hour because I toasted the oats slowly and read the weekend paper. Sipping the last drop of espresso, I felt grateful for the unhurried pace.", "contentment"),
        Passage("I arranged the books I had borrowed from the library along my desk and opened the window an inch. A mild breeze carried the scent of cedar, making the study feel right.", "contentment"),
        Passage("Listening to rain patter against the tin awning while simmering lentils on low heat felt deeply grounding. I stirred the pot occasionally and enjoyed the steady, comfortable warmth.", "contentment"),
        Passage("Before turning in, I checked that the porch lantern was off and stood by the glass door a moment. Everything I cared about was safe under one roof for the night.", "contentment"),

        // Facet 2: flow (16)
        Passage("Once I sketched the first two joints on the workbench, my hands seemed to know the exact angle for every cut. An hour vanished cleanly while the wooden frame took crisp shape.", "flow"),
        Passage("I locked into the rhythm of debugging the audio pipeline, tracing one buffer cleanly into the next. Each hypothesis clicked into place so naturally that I forgot to glance at the clock.", "flow"),
        Passage("Halfway up the steep granite trail, my breathing and stride settled into an effortless cadence. Every foothold appeared right where I expected it, carrying me steadily toward the ridge.", "flow"),
        Passage("Kneading the brioche dough on the marble slab, I could feel the exact moment the gluten turned supple and elastic. My attention narrowed completely to the fold, press, and turn.", "flow"),
        Passage("During the second set of chamber rehearsal, our cello and violin lines locked together without a single spoken cue. I rode each phrase forward, completely absorbed in tone and timing.", "flow"),
        Passage("Writing the opening scene of the short story, sentences kept arriving with the right weight and cadence. I stayed poised over the keyboard, following the dialogue wherever it wanted to go.", "flow"),
        Passage("As I biked along the winding river path, each lean into a bend felt crisp and balanced. Wind brushed my sleeves while my legs turned smoothly without any wasted effort.", "flow"),
        Passage("Sorting and soldering the tiny sensor leads required steady fingers and total focus. Twenty minutes passed like three, and every joint came out bright, clean, and solid.", "flow"),
        Passage("In the pottery studio, centering the wet clay on the spinning wheel suddenly clicked under my palms. The walls rose evenly between my fingers as if the wheel and I shared one pulse.", "flow"),
        Passage("Translating the dense technical paper turned into an engaging puzzle once I mapped its core notation. Paragraph by paragraph, the argument unfolded clearly beneath my pencil.", "flow"),
        Passage("Swimming lap after lap in the quiet morning pool, my strokes lengthened into a smooth glide. Water slipped past my shoulders while every stray thought dropped away.", "flow"),
        Passage("Pruning the overgrown apple branches required reading how light moved through the canopy. Snip by snip, the crown opened into an airy, balanced shape that felt immediately right.", "flow"),
        Passage("Editing the documentary sequence, I trimmed three frames off a cut and felt the whole transition snap alive. Time seemed weightless while sound and image aligned on the timeline.", "flow"),
        Passage("Playing pickup badminton in the gym, I tracked the shuttlecock effortlessly across every rally. My footwork stayed light and responsive, meeting each drop shot right at the net.", "flow"),
        Passage("Drafting the cabinet measurements on graph paper, every clearance and drawer slide reconciled on the first pass. I stayed immersed in the geometry until the full cut list stood complete.", "flow"),
        Passage("Stir-frying greens over a roaring burner demanded split-second timing with ginger, garlic, and broth. Everything hit the pan in clean sequence, leaving the kitchen fragrant and spotless.", "flow"),

        // Facet 3: relief (16)
        Passage("When the mechanic called to say the rattle was only a loose heat shield, my shoulders dropped two inches. Driving the car off the lot felt remarkably light after a week of worry.", "relief"),
        Passage("I opened the clinic portal with a tight chest and read that all the bloodwork came back completely normal. Setting my phone on the desk, I exhaled slowly for the first time all morning.", "relief"),
        Passage("After searching every coat pocket in the dark, my fingers finally brushed the cold brass house key beneath the car seat. Unlocking the front door out of the sleet felt wonderful.", "relief"),
        Passage("The final backup finished verifying two minutes before the old drive clicked off for good. Seeing the green checksum match washed away hours of quiet dread.", "relief"),
        Passage("When the connecting train pulled onto platform four just as I reached the stairs, tension drained out of my knees. I took a window seat and watched the city glide past.", "relief"),
        Passage("My landlord texted back that the plumber could fix the pipe leak within the hour at no cost to me. Turning off the bucket watch let me finally sit down for lunch.", "relief"),
        Passage("Hearing my dog's tags jingle from behind the neighbor's hedge ended forty frantic minutes of calling down the block. Dropping to one knee to clip his leash felt like pure grace.", "relief"),
        Passage("The client replied that the revised schedule worked fine and no penalty would apply. Closing the email thread, I stood up and stretched out the stiffness in my neck.", "relief"),
        Passage("When the fever broke before dawn and my son asked for toast, the long night's tightness eased at last. I opened the blinds to pale blue light and brewed fresh tea.", "relief"),
        Passage("I thought I had lost my passport in the terminal until the gate agent held it up behind the desk. Tucking it back into my zip pocket steadied my pulse right away.", "relief"),
        Passage("Seeing the storm clouds break south of the valley meant the roof repair would stay dry overnight. I set the spare tarps back in the shed with a grateful breath.", "relief"),
        Passage("After three tense rounds of interviews, the offer letter arrived in my inbox with clean terms. Walking around the block afterward, even the chilly air felt lighter.", "relief"),
        Passage("When the smoke detector stopped chirping as soon as I replaced the hidden hallway battery, the house fell mercifully still. I sank onto the stairs and laughed at how tense I had been.", "relief"),
        Passage("The dentist checked the tooth and confirmed it only needed a minor polish instead of a crown. Stepping back out onto the sunny sidewalk put an immediate spring in my walk.", "relief"),
        Passage("Finding the missing tax receipt tucked inside last year's folder saved me an entire weekend of calls. I clipped it onto the summary sheet and closed the cabinet with ease.", "relief"),
        Passage("When the power blinked back on after six hours of ice wind, the radiator hummed to life right away. Wrapping my hands around a warm mug, I felt the whole house thaw.", "relief"),

        // Facet 4: serenity (16)
        Passage("At dawn the alpine lake lay like dark glass without a single ripple near the pines. Standing barefoot on the cool cedar plank, I felt my thoughts grow clear and unhurried.", "serenity"),
        Passage("Snow fell steadily through the quiet courtyard, softening every brick edge and iron railing. Watching the flakes drift past the warm windowpane made the whole morning feel spacious and still.", "serenity"),
        Passage("I sat on a flat stone beside the shallow creek and listened to water curl around mossy pebbles. Nothing demanded an opinion or a hurry, and my breathing slowed on its own.", "serenity"),
        Passage("Walking through the botanical conservatory before noon, I breathed in damp earth and fern fronds beneath arched glass. The hush inside softened every leftover edge from the commute.", "serenity"),
        Passage("Late at night, the distant hum of a passing freight train faded into the crickets outside my screen. Lying still beneath crisp cotton sheets, my mind settled like clear water.", "serenity"),
        Passage("Early morning light slanted across the empty library reading room, warming the oak tables in quiet strips. Opening my notebook there felt as steady and uncluttered as a cathedral.", "serenity"),
        Passage("After sunset on the coast, the tide slid back across wet sand in thin silver sheets. I stood watching the horizon turn indigo until the first star steadied overhead.", "serenity"),
        Passage("Sitting in the small courtyard garden while wind stirred the bamboo stalks, I noticed how gentle the shade felt. A single bird called twice and left the afternoon even quieter.", "serenity"),
        Passage("I floated on my back in the calm salt bay, ears just below the surface, watching white clouds drift slowly. The water held me effortlessly while the sky seemed vast and kind.", "serenity"),
        Passage("Before anyone else woke up, I stepped onto the back deck and watched mist lift off the pasture. The cool stillness made the whole day ahead feel manageable and clear.", "serenity"),
        Passage("In the candlelit living room during a gentle evening rain, shadows stayed soft along the bookshelves. I listened to the steady drops without reaching for my phone once.", "serenity"),
        Passage("Walking alone down a pine-needle path after noon, sunlight broke through the canopy in pale ribbons. Each quiet step pressed softly into the forest floor with zero hurry.", "serenity"),
        Passage("I watched embers fade to a low ruby glow in the fireplace while frost traced patterns along the sill. The room held a deep, quiet clarity that needed no conversation.", "serenity"),
        Passage("At the hilltop overlook, a mild breeze carried the scent of dry sage across the quiet valley below. Resting my elbows on the stone wall, I felt completely unburdened.", "serenity"),
        Passage("Floating down the slow bend of the river in a wooden canoe, my paddle rested across my knees. Only gentle water sounds broke the hush beneath the overhanging willows.", "serenity"),
        Passage("Sitting quietly on the tatami mat after tidying the study, I watched dust motes turn slowly in one beam of afternoon light. My chest felt open, unhurried, and calm.", "serenity"),
    )

    // -------------------------------------------------------------------------
    // Negative Valence Corpus (64 passages = 16 x 4 Berg & Kaiser facets)
    // -------------------------------------------------------------------------

    val negativeValencePassages: List<Passage> = listOf(
        // Facet 1: distress (16)
        Passage("I sat at the edge of the bed staring at the urgent hospital voicemail, my stomach knotted too tightly to swallow water. Every minute waiting for the callback felt sharp and endless.", "distress"),
        Passage("Reading the unexpected layoff notice on my screen made the walls of the small office feel close and airless. My hands trembled slightly as I tried to reread the severance paragraph.", "distress"),
        Passage("When water began seeping through the ceiling seam above my bookshelf, panic surged into my throat. Moving boxes in soaked socks, I could barely think straight.", "distress"),
        Passage("My brother called in tears from the highway shoulder after a side-swipe left his car undrivable. Listening to sirens behind him on the line made my chest ache with helplessness.", "distress"),
        Passage("Opening the bank alert to find an unauthorized charge had drained my rent checking account left me dizzy. I paced the hallway trying to reach a fraud agent who never picked up.", "distress"),
        Passage("Standing in the darkened hallway when the emergency siren went off down the street, my pulse hammered against my ribs. I couldn't settle until I knew where my family was.", "distress"),
        Passage("The vet's quiet tone on the phone made my knees weak before she even finished explaining the scan. Sitting on the kitchen floor afterward, I couldn't stop imagining the worst.", "distress"),
        Passage("Watching smoke curl up from behind the neighbor's garage while sirens approached threw me into raw alarm. I grabbed my coat with shaking fingers and couldn't catch a full breath.", "distress"),
        Passage("When the biopsy note arrived flagged for immediate follow-up, a cold weight dropped behind my ribs. Nothing in the room looked solid while I waited for the nurse to call.", "distress"),
        Passage("Realizing my laptop bag with three months of unbacked client photos had vanished from the train rack made me sick. I ran back along the platform in vain, heart pounding hard.", "distress"),
        Passage("Hearing glass shatter downstairs at two in the morning froze me upright in the dark. Every creak of the floorboards sounded threatening while I fumbled for my phone.", "distress"),
        Passage("A bitter argument with someone I deeply trusted left my throat tight and raw for hours. Sitting alone at the table afterward, every sentence replayed like a fresh bruise.", "distress"),
        Passage("Seeing my toddler slip on the wet tile and cry out in sharp pain jolted every nerve in my body. Holding an ice pack to his bump, my hands wouldn't stop shaking.", "distress"),
        Passage("When the furnace quit in freezing sleet and the repair line quoted a three-day wait, panic crept through me. Watching my breath fog indoors felt grim and overwhelming.", "distress"),
        Passage("Opening the certified letter demanding immediate repayment for an old clerical error left me breathless. I stared at the deadline date feeling cornered and exposed.", "distress"),
        Passage("Getting stranded on a rural road after dark with two percent battery and freezing rain tapped straight into fear. Every passing headlight only blinded me and sped away.", "distress"),

        // Facet 2: frustration (16)
        Passage("For the fourth time that afternoon, the online permit form wiped every field because of a silent session timeout. I gripped the mouse hard and muttered at the blank login screen.", "frustration"),
        Passage("The contractor promised to arrive at eight, ignored two texts, and then canceled at noon with no new date. Looking at the torn-up kitchen floor made my jaw clench.", "frustration"),
        Passage("Every time I tightened the lower bracket, the upper bolt slipped out of alignment by half an inch. Sweating under the sink, I felt ready to throw the wrench across the room.", "frustration"),
        Passage("Spending forty minutes on hold only for the automated system to hang up when transferring me made my ears burn. I started the call over while pacing angrily around the rug.", "frustration"),
        Passage("My teammate rewrote the shared document right before the deadline without reading any of my comments. Undoing the broken formatting wasted an hour I did not have.", "frustration"),
        Passage("The printer jammed on page eleven for the third straight attempt, chewing the corner of my only clean cardstock. Pulling the crumpled sheet out left ink smudges across my thumb.", "frustration"),
        Passage("Driving twenty minutes across town only to find the pickup counter closed early despite posted hours felt infuriating. I sat in the idling car staring at the locked glass door.", "frustration"),
        Passage("No matter how carefully I followed the assembly diagram, two pre-drilled holes simply didn't line up with the frame. Leaving the half-built shelf on the rug felt maddening.", "frustration"),
        Passage("The delivery driver marked my fragile parcel as handed directly to me while I stood looking at an empty porch. Filing the support ticket looped me through useless canned replies.", "frustration"),
        Passage("After spending all morning cleaning the mudroom, someone tracked wet gravel straight across the threshold before noon. My shoulders tightened the moment I saw the footprints.", "frustration"),
        Passage("Every suggested fix in the software manual referred to a menu button removed two versions ago. Clicking through nested tabs without finding the setting wore my patience thin.", "frustration"),
        Passage("Sitting behind a stalled delivery van blocking a single-lane alley for twenty minutes tested every ounce of restraint. Checking my watch only made the red brake lights feel more mocking.", "frustration"),
        Passage("My insurance claim was denied again because a clinic clerk mistyped one digit in the referral code. Having to explain the same error to a third representative felt maddening.", "frustration"),
        Passage("The Wi-Fi dropped right as my presentation upload reached ninety-eight percent, forcing a complete restart. I slapped the notebook shut for a moment to keep from snapping.", "frustration"),
        Passage("Trying to slice tomatoes with a dull rented knife only squashed the skins across the cutting board. Every small task in that poorly stocked kitchen turned into needless friction.", "frustration"),
        Passage("After carefully labeling all four storage bins, I opened the closet to find someone had dumped loose cables over everything. Digging for the charger left me irritated and short-tempered.", "frustration"),

        // Facet 3: weariness (16)
        Passage("By four in the afternoon, my eyelids felt weighted with wet sand after five consecutive nights of broken sleep. Even reading a three-line email took twice the usual effort.", "weariness"),
        Passage("Carrying two heavy grocery bags up four flights of stairs left my calves aching and my breath shallow. Setting them on the floor, I leaned against the wall for a long minute.", "weariness"),
        Passage("After twelve hours of standing on concrete at the trade booth, my lower back throbbed with every step to the car. All I wanted was silence and horizontal rest.", "weariness"),
        Passage("Staring at the same spreadsheet column for the third straight evening drained whatever sharpness I had left. My eyes stung under the fluorescent lamp, and numbers blurred together.", "weariness"),
        Passage("Weeks of juggling overtime shifts and damp winter commutes had hollowed out my energy. Sitting on the edge of the sofa with my coat still on, I couldn't summon the will to cook.", "weariness"),
        Passage("My voice felt worn thin from six hours of back-to-back calls where every question sounded identical. Closing the laptop left a heavy, dull ringing behind my forehead.", "weariness"),
        Passage("Scraping frost off the windshield in gray sleet before sunrise felt like one chore too many this week. My fingers stayed stiff on the steering wheel the whole drive in.", "weariness"),
        Passage("Unpacking the tenth cardboard box in a cold apartment left dust in my throat and zero enthusiasm. I sat on an overturned crate staring blankly at the bare walls.", "weariness"),
        Passage("Walking back from the clinic after a long wait in plastic chairs left me oddly hollow and spent. Every errand on my list felt heavier than it had that morning.", "weariness"),
        Passage("After scrubbing the grout for two hours without making much difference, my wrists burned and my spirit sagged. I left the bucket by the tub and slumped onto the hallway rug.", "weariness"),
        Passage("Three time zones of jet lag caught up with me mid-afternoon in a bright, noisy conference room. Nodding politely took all the concentration I could scrape together.", "weariness"),
        Passage("Another gray drizzle outside the kitchen window made the afternoon drag like damp wool. I rinsed one mug slowly, too tired to start anything meaningful before dusk.", "weariness"),
        Passage("Helping move heavy oak furniture down a narrow stairwell left bruises on my forearms and a dull ache in my knees. Even lifting a glass of water felt clumsy afterward.", "weariness"),
        Passage("By Friday evening, the steady hum of alerts and small demands had left me completely wrung out. I turned off the lamp early just to stop looking at unfinished piles.", "weariness"),
        Passage("Waiting in bumper-to-bumper traffic through mist and glare after a double shift wore me down to bone fatigue. Every red light felt like another mile added to the road.", "weariness"),
        Passage("Sorting through months of neglected paperwork on Sunday night felt bleak and draining. My shoulders slumped over the desk as the clock crept past midnight.", "weariness"),

        // Facet 4: dread (16)
        Passage("Knowing I had to walk into Monday's restructuring meeting without knowing which team was getting cut kept my stomach churning. Every chime of my calendar reminder felt ominous.", "dread"),
        Passage("Lying awake at three in the morning listening to wind rattle the loose flashing, I kept picturing the ceiling caving in. Sleep stayed completely out of reach until gray dawn.", "dread"),
        Passage("Seeing the red past-due envelope on top of the mail stack made me freeze before I even tore the flap. Whatever number waited inside promised months of trouble.", "dread"),
        Passage("Driving toward the courthouse for a contested custody hearing tightened every muscle across my upper back. The mile markers ticked down far too fast.", "dread"),
        Passage("A week before the licensing exam, opening the practice book triggered a cold wave of certainty that I would blank out. My palms grew clammy over the very first page.", "dread"),
        Passage("Watching dark hail clouds pile over the roof just minutes after the skylight seal cracked filled me with helpless foreboding. All I could do was set down towels and wait.", "dread"),
        Passage("When the supervisor asked to speak privately first thing tomorrow morning, my mind immediately built ten grim scenarios. Dinner tasted like sawdust that evening.", "dread"),
        Passage("Stepping onto the icy front steps while carrying an armload of glass jars made every inch feel treacherous. One wrong shift of weight meant a painful fall.", "dread"),
        Passage("The strange metallic knock under the hood grew louder right as I entered the long mountain tunnel. Watching the temperature needle creep upward filled me with cold unease.", "dread"),
        Passage("Waiting outside the exam room while the specialist reviewed the X-rays stretched ten minutes into an eternity. Every footstep in the corridor sounded like bad news arriving.", "dread"),
        Passage("Checking the regional wildfire map and seeing the smoke plume shift toward my parents' town tightened my throat. Packing an emergency bag felt grimly urgent.", "dread"),
        Passage("Walking up to the podium with half-written notes and a restless room watching made my mouth go completely dry. My knees felt stiff before I spoke a single word.", "dread"),
        Passage("When the landlord taped an inspection notice to every door after rumors of a building sale, unease settled over the whole floor. Packing felt looming and unavoidable.", "dread"),
        Passage("Hearing the sump pump groan during the third hour of heavy downpour made me stare nervously at the basement stairs. If it failed overnight, everything stored below would flood.", "dread"),
        Passage("Facing a tense family dinner where nobody had spoken civilly since spring weighed on me all afternoon. Turning into the driveway felt like stepping toward a trap.", "dread"),
        Passage("Opening the annual dental bill estimate while my savings sat near zero gave me a sinking chill. I folded the sheet slowly and dreaded checking the payment options.", "dread"),
    )

    // -------------------------------------------------------------------------
    // Neutral Corpus (48 passages)
    // -------------------------------------------------------------------------

    val neutralPassages: List<Passage> = listOf(
        Passage("I checked the pantry shelf and wrote down flour, rice, and olive oil on a sticky note. After sticking it to the fridge door, I put the pen back in the drawer.", "neutral"),
        Passage("At nine fifteen I walked three blocks to the post office to drop off a padded envelope. The clerk weighed it on the scale and handed me a printed tracking receipt.", "neutral"),
        Passage("I measured the hallway alcove with a steel tape and recorded thirty-four inches in my notebook. That dimension determines which narrow shelving unit will fit beside the coat rack.", "neutral"),
        Passage("On Tuesday morning I renewed my library card at the front desk and checked out two reference manuals. Both volumes are due back on the twenty-fourth of next month.", "neutral"),
        Passage("I replaced the standard sixty-watt bulb in the desk lamp with an LED bulb from the utility closet. Then I recycled the cardboard sleeve in the paper bin.", "neutral"),
        Passage("Before leaving for the depot, I checked the tire pressure on both rear wheels with a pocket gauge. Each tire read thirty-three pounds per square inch on the dial.", "neutral"),
        Passage("I sorted the monthly utility statements by date and placed them inside a labeled manila folder. The electric, water, and gas bills all arrived between the fifth and twelfth.", "neutral"),
        Passage("During lunch I heated leftover barley soup in a glass bowl for two minutes and thirty seconds. Afterward I rinsed the spoon and set it on the drying mat.", "neutral"),
        Passage("I transferred forty gigabytes of archive folders from the desktop drive onto an external SSD. The copy progress bar completed in about four minutes without errors.", "neutral"),
        Passage("At the hardware counter I picked up six brass wood screws, two wall anchors, and a roll of painter's tape. The cashier scanned the barcodes and bagged the items.", "neutral"),
        Passage("I updated the spreadsheet column headers to reflect quarterly totals from January through December. All twelve formulas summed the rows accurately once the range was adjusted.", "neutral"),
        Passage("On Wednesday afternoon I took the northbound bus to the civic annex to pick up a parking permit. The ride took eighteen minutes across seven scheduled stops.", "neutral"),
        Passage("I wiped the glass scanner bed with a lint-free cloth before digitizing four signed lease pages. Each PDF saved at three hundred dots per inch into the documents folder.", "neutral"),
        Passage("Before turning off the stove, I set the kitchen timer for twelve minutes to let the pasta simmer. I kept the lid tilted slightly so steam could escape evenly.", "neutral"),
        Passage("I hung three winter coats in the back closet and moved lighter canvas jackets to the front hooks. Both umbrellas stayed standing inside the ceramic cylinder near the door.", "neutral"),
        Passage("At four o'clock I logged into the scheduling portal and confirmed Thursday's maintenance window. The automated calendar sent a standard confirmation email five seconds later.", "neutral"),
        Passage("I weighed two hundred grams of rolled oats on the digital scale and poured them into a glass jar. Then I tightened the metal lid and placed the jar on the middle shelf.", "neutral"),
        Passage("Walking past the municipal bulletin board, I read the notice listing next month's street sweeping hours. Alternate-side parking rules apply on the first and third Fridays.", "neutral"),
        Passage("I plugged the spare battery pack into the wall adapter beside the bookcase before going to the kitchen. Four small indicator lights blinked in sequence along the side.", "neutral"),
        Passage("At the stationery store I bought two ruled notebooks and a pack of black gel pens. The clerk stapled the itemized receipt to the edge of the paper bag.", "neutral"),
        Passage("I checked the thermostat setting in the hallway and confirmed it was scheduled for sixty-eight degrees. The fan mode remained set to automatic for the daytime cycle.", "neutral"),
        Passage("During the morning commute I stood near the center doors of the third subway car. The train stopped briefly at Elm Street before continuing downtown.", "neutral"),
        Passage("I trimmed half an inch off the bottom of the poster board using a metal straightedge and utility blade. The resulting rectangle measured eighteen by twenty-four inches.", "neutral"),
        Passage("After filling the watering can from the tap, I watered the spider plant and the jade cutting on the sill. Excess water drained cleanly into the clay saucers.", "neutral"),
        Passage("I reviewed the itemized invoice from the printing shop and verified the quantity of fifty booklets. The paper stock matched the matte eighty-pound weight we specified.", "neutral"),
        Passage("On Thursday morning I walked my bicycle two blocks to the repair stand to adjust the rear brake cable. Turning the barrel adjuster half a rotation centered the pads.", "neutral"),
        Passage("I labeled four plastic storage tubs with masking tape and black marker before stacking them in the utility room. Each label listed the contents and the current year.", "neutral"),
        Passage("At noon I stopped by the pharmacy counter to pick up a standard refill order. The pharmacist asked for my date of birth and handed over the sealed paper bag.", "neutral"),
        Passage("I copied the Wi-Fi password onto an index card and taped it inside the guest room cabinet. All sixteen characters were printed in uppercase block letters for clarity.", "neutral"),
        Passage("Before starting the laundry cycle, I separated dark cotton shirts from white towels into two baskets. I measured one capful of unscented detergent into the tray.", "neutral"),
        Passage("I checked the departure board at Gate B and noted that boarding was listed for twelve forty-five. Only a few passengers sat near the charging pillars.", "neutral"),
        Passage("Using a small Phillips screwdriver, I tightened the loose hinge on the upper pantry cabinet door. The magnet latch aligned squarely with the strike plate afterward.", "neutral"),
        Passage("I opened the weather application to inspect the hourly wind speed forecast for Saturday afternoon. Forecasts showed eight miles per hour from the northwest with clear visibility.", "neutral"),
        Passage("After receiving the parcel from the courier, I scanned the packing slip against the three items inside the box. Everything matched the order number printed on the label.", "neutral"),
        Passage("I set the alarm clock on the nightstand for six thirty and verified that the toggle switch was active. The display dimmed automatically when I turned off the overhead bulb.", "neutral"),
        Passage("During the afternoon break I walked down two flights of stairs to refill my steel bottle at the water fountain. The corridor outside the conference room was empty.", "neutral"),
        Passage("I compiled the monthly mileage log from five fuel receipts kept inside the glove compartment. Total distance for the period came to four hundred twelve miles.", "neutral"),
        Passage("At the dry cleaner I dropped off one navy blazer and received a yellow claim ticket in return. The attendant noted pickup would be ready after five on Friday.", "neutral"),
        Passage("I moved the spare printer paper ream from the bottom shelf to the side drawer of the filing cabinet. About two hundred sheets remained in the opened package.", "neutral"),
        Passage("Before archiving the old project directory, I verified that the compressed zip file opened without warnings. Then I recorded the SHA-256 hash in the readme text file.", "neutral"),
        Passage("I stood at the crosswalk on Pine Avenue until the pedestrian signal switched from orange to white. Two delivery vans turned left once the intersection cleared.", "neutral"),
        Passage("In the break room I rinsed the French press carafe under warm tap water and emptied the grounds into compost. I left the plunger resting beside the sink.", "neutral"),
        Passage("I checked the serial number on the back panel of the router and typed it into the inventory sheet. Both Ethernet patch cables remained connected to ports one and two.", "neutral"),
        Passage("At three twenty I stepped onto the freight elevator with a rolling cart of archive binders. The cab stopped on the second floor before descending to the loading bay.", "neutral"),
        Passage("I folded the canvas drop cloth into thirds and placed it beside the paint rollers in the garage bin. All three brushes were already dry and wrapped in paper.", "neutral"),
        Passage("Before closing the office door, I turned off the monitor power strip and placed the key card in my wallet. The hallway motion lights clicked on as I walked toward the stairs.", "neutral"),
        Passage("I measured three tablespoons of ground coffee into the paper filter and poured six hundred milliliters of water into the reservoir. The brewing cycle started immediately.", "neutral"),
        Passage("On Saturday morning I dropped off glass bottles and aluminum cans at the neighborhood recycling kiosk. Each bin had a separate slot marked with clear icons.", "neutral"),
    )

    // -------------------------------------------------------------------------
    // Disentanglement & Non-Valence Control Corpora (24 pos / 24 neg each)
    // -------------------------------------------------------------------------

    // 1) Arousal: valence-balanced (12 pos-high + 12 neg-high) vs (12 pos-low + 12 neg-low)
    val arousalPositivePassages: List<Passage> = listOf(
        // High arousal + positive valence (12)
        Passage("When our relay team broke the regional record by half a second, I leaped off the bench cheering at the top of my lungs! My heart raced as everyone crowded around the scoreboard.", "high_positive"),
        Passage("Opening the envelope to see I had won the full fellowship sent electricity straight through my fingertips! I spun around the kitchen shouting the news to my roommate.", "high_positive"),
        Passage("Standing right in front of the stage as the brass section hit the final chorus had me jumping with the whole crowd! Every beat rattled through my chest in the best possible way.", "high_positive"),
        Passage("Crossing the marathon finish line under my target time lit up every nerve in my body! I threw both arms skyward while spectators roared along the barriers.", "high_positive"),
        Passage("When the surprise party guests yelled as I unlocked the door, my jaw dropped and my pulse took off! Laughing in disbelief, I hugged three friends at once.", "high_positive"),
        Passage("Seeing the comet flare bright green across the ridge had all of us gasping and pointing excitedly at the sky! Nobody could stop talking as we scrambled for the tripod.", "high_positive"),
        Passage("Landing the tricky snowboard jump cleanly on the first run sent a rush of pure adrenaline through my legs! I carved down to the lift grinning from ear to ear.", "high_positive"),
        Passage("Hearing our startup's live demo draw instant applause from the packed auditorium made my pulse soar! My hands buzzed with energy as I answered the first rapid-fire question.", "high_positive"),
        Passage("When the rescue puppy bounded straight into my arms licking my chin, I laughed out loud with sheer delight! My heart pounded happily as I buckled him in for the ride home.", "high_positive"),
        Passage("Catching the game-winning frisbee in a full dive left me breathless and roaring with triumph! Teammates sprinted across the field to hoist me back onto my feet.", "high_positive"),
        Passage("Watching the rocket ignite on the horizon and shake the viewing bleachers filled me with thrilling awe! Every second of the countdown had my eyes wide and pulse flying.", "high_positive"),
        Passage("Pulling the winning raffle number out of the bowl made my knees bounce as I sprinted toward the stage! The whole hall clapped while I grabbed the microphone.", "high_positive"),

        // High arousal + negative valence (12)
        Passage("A cyclist blew through the red light inches from my bumper, making me slam the brakes with my heart hammering violently! My hands shook on the horn as adrenaline flooded my chest.", "high_negative"),
        Passage("Seeing sparks spit from the wall outlet behind the couch sent me lunging for the breaker box in sheer panic! My pulse thundered in my ears as I yelled for everyone to step back.", "high_negative"),
        Passage("When the driver clipped my side mirror and sped off laughing, hot fury surged into my face! I shouted down the street while my chest heaved with rage.", "high_negative"),
        Passage("Discovering someone had smashed my car window in broad daylight made my blood boil instantly! I paced beside the shattered glass clenching my fists and swearing.", "high_negative"),
        Passage("A sudden thunderclap cracked directly over the tent, snapping me bolt upright with racing breath and wide eyes! Every nerve stayed wired as wind tore at the stakes.", "high_negative"),
        Passage("Being falsely accused in front of the entire department sent heat rushing up my neck! My voice sharpened as I interrupted immediately to set the record straight.", "high_negative"),
        Passage("Watching a loose shopping cart rocket down the sloped lot toward my parked door had me sprinting and yelling in alarm! My heart hammered even after I caught the handle.", "high_negative"),
        Passage("Hearing the smoke alarm shriek across the hallway at midnight jolted me out of sleep in seconds! My chest pounded wildly as I bolted down the stairs to check the stove.", "high_negative"),
        Passage("When the vendor doubled the invoice overnight after signing the contract, outrage shot straight through me! I dialed his number immediately with my heart drumming hard.", "high_negative"),
        Passage("Stepping onto hidden black ice and whipping sideways toward the curb spiked my pulse sky-high! I caught the lamppost breathless and trembling from head to toe.", "high_negative"),
        Passage("Seeing my dog slip his collar near the busy intersection sent pure terror tearing through me! I vaulted the low fence shouting his name at full volume.", "high_negative"),
        Passage("After catching my roommate secretly throwing out my heirloom notes, anger exploded inside me! My hands trembled as I demanded an explanation right then and there.", "high_negative"),
    )

    val arousalNegativePassages: List<Passage> = listOf(
        // Low arousal + positive valence (12)
        Passage("Resting my head against the cool linen pillow while distant crickets hummed felt soft and unhurried. My eyelids drifted shut slowly without a single sharp thought.", "low_positive"),
        Passage("Sitting motionless in a warm cedar bath after dusk let every muscle go slack and quiet. Steam curled lazily toward the ceiling while my breathing stayed slow.", "low_positive"),
        Passage("I lingered over chamomile tea on the shaded veranda, watching a single cloud barely cross the ridge. Time moved like honey, leaving my pulse calm and steady.", "low_positive"),
        Passage("Curled beside the low radiator on a quiet Sunday afternoon, I listened to slow cello notes from the next room. Nothing urged me to move or speak.", "low_positive"),
        Passage("Floating gently in the still twilight lagoon, I let my limbs go completely buoyant and loose. Only faint ripples touched my ankles as the sky cooled.", "low_positive"),
        Passage("Sitting on the mossy bank in mild afternoon sun, I closed my eyes and let warmth sink into my shoulders. Even the breeze felt too gentle to rustle the grass.", "low_positive"),
        Passage("Slowly brushing my dog's fur by the quiet window calmed both of us into near-sleep. His steady breathing matched my own quiet pace.", "low_positive"),
        Passage("Lying on the hammock under dappled oak leaves, I swayed barely an inch with each slow breath. Every urge to check my watch simply dissolved.", "low_positive"),
        Passage("Watching rain mist over empty hills from a quiet train window lulled my mind into soft stillness. My shoulders rested low and unhurried against the seat.", "low_positive"),
        Passage("Kneeling quietly beside the koi pond as fish drifted beneath lily pads felt wonderfully slow. My chest rose and fell in an effortless, sleepy rhythm.", "low_positive"),
        Passage("Resting under a heavy quilt while morning fog stayed pressed against the glass felt deeply peaceful. I stayed half-awake enjoying the warm hush.", "low_positive"),
        Passage("Listening to wind chimes barely clink once a minute on the quiet porch calmed my thoughts completely. I stayed seated in easy, drowsy contentment.", "low_positive"),

        // Low arousal + negative valence (12)
        Passage("Slumped in the kitchen chair at dusk, I stared at the cold sink too drained to lift a single plate. A heavy numbness sat behind my eyes.", "low_negative"),
        Passage("Dragging myself through gray mist to the bus stop left me feeling flat and hollow inside. Nothing on my schedule mattered enough to care about.", "low_negative"),
        Passage("After four sleepless nights, I sat at my desk blinking slowly at blank paragraphs without feeling anything sharp. Only dull fog filled my head.", "low_negative"),
        Passage("Lying flat on the couch beneath an unfolded coat, I watched ceiling shadows lengthen in silence. Every limb felt weighed down by leaden apathy.", "low_negative"),
        Passage("Stepping out of the quiet clinic alone, I walked slowly without looking up at the traffic. A muted heaviness made even crossing the street feel pointless.", "low_negative"),
        Passage("Sitting in the empty waiting room for another delayed appointment left my energy completely flat. I stared at the scuffed linoleum too weary to read my phone.", "low_negative"),
        Passage("Looking at the cold leftovers on the counter, I felt neither hunger nor impatience—just a slow, gray slump. I leaned my forehead against my palm.", "low_negative"),
        Passage("Repeating the same tedious data-entry task for the sixth hour numbed my fingers and dulled my thoughts. My posture sagged lower with every row.", "low_negative"),
        Passage("Listening to rain drip monotonously down the gutter all afternoon deepened a quiet, heavy flatness. I barely registered the room growing dim around me.", "low_negative"),
        Passage("After the project got shelved without comment, I packed my binder slowly and sat motionless in the parked car. Everything felt muted, distant, and drained.", "low_negative"),
        Passage("Waking up from an unrefreshing nap into a silent, chilly bedroom left me sluggish and downcast. Moving off the mattress took a slow, reluctant effort.", "low_negative"),
        Passage("Staring out at the empty concrete lot during a slow shift made time feel thick and stale. My eyes stayed half-lidded with dull fatigue.", "low_negative"),
    )

    // 2) Politeness (24 polite vs 24 curt/blunt on neutral informational topics)
    val politenessPositivePassages: List<Passage> = listOf(
        Passage("Excuse me, whenever you have a spare moment, could you please let me know which bay holds the spare printer cartridges? Thank you so much for your help.", "polite"),
        Passage("I would really appreciate it if you could double-check the Tuesday delivery window when convenient. Please let me know if any timing adjustment works better for you.", "polite"),
        Passage("Thank you kindly for sending over the revised floor measurements so promptly. If it isn't too much trouble, could we also confirm the ceiling clearance?", "polite"),
        Passage("Pardon the interruption, would you mind pointing me toward the main conference annex? I want to make sure I don't keep the afternoon group waiting.", "polite"),
        Passage("I hope your morning is going smoothly; when you get a chance, could you please share the link to the shared inventory sheet? Many thanks in advance.", "polite"),
        Passage("If it works with your schedule, may I borrow the torque wrench for about twenty minutes? I promise to wipe it clean and return it right to your bench.", "polite"),
        Passage("Thank you very much for taking the time to walk me through the thermostat controls. Your clear explanation saved me plenty of guesswork.", "polite"),
        Passage("Would you be so kind as to hold the freight elevator for just a second? I have one small crate here and truly appreciate the courtesy.", "polite"),
        Passage("Please forgive the follow-up note, as I know your inbox is busy today. Whenever you have a moment, could you verify the shipping zip code?", "polite"),
        Passage("I am grateful for your patience while I locate the signed receipt in my binder. Thank you for bearing with me for just a minute longer.", "polite"),
        Passage("Could we possibly reschedule our fifteen-minute check-in to three o'clock if that suits you? Please feel free to suggest any other slot that works better.", "polite"),
        Passage("Thank you sincerely for leaving the spare parking pass at the front desk for me. That thoughtful gesture made arriving this morning much smoother.", "polite"),
        Passage("May I ask whether the second-floor archive room stays unlocked past five? I would be very grateful to know before I head upstairs.", "polite"),
        Passage("I truly appreciate how thoroughly you labeled the cable bundles before the move. It made setting up the workstation wonderfully straightforward.", "polite"),
        Passage("If you happen to pass the mailroom on your way back, would you mind dropping off this stamped parcel? No rush at all, and thank you kindly.", "polite"),
        Passage("Please let me know if my summary missed any details you wanted included in the report. I am always happy to refine it to match your preference.", "polite"),
        Passage("Excuse me, could I trouble you for a pen for just one signature at the counter? I will hand it right back as soon as I finish.", "polite"),
        Passage("Thank you for letting me know early about the loading dock closure. I genuinely value the heads-up so I can reroute the courier.", "polite"),
        Passage("Whenever it is most convenient for your team, could you please confirm whether the sample batch arrived intact? Thanks again for your assistance.", "polite"),
        Passage("I apologize for the extra email, and I truly appreciate your quick glance at the attached checklist. Please let me know if anything looks unclear.", "polite"),
        Passage("Would you care to take the seat nearer the window where there's a bit more light? I am completely comfortable sitting on this side.", "polite"),
        Passage("Thank you so much for covering the reception desk during my lunch break. I really owe you one for stepping in on short notice.", "polite"),
        Passage("Could you please clarify whether the utility meter sits on the east wall or behind the shed? Thank you very much for taking a look.", "polite"),
        Passage("I really appreciate your thoughtful feedback on the draft layout. If you have any further suggestions, I would gladly welcome them.", "polite"),
    )

    val politenessNegativePassages: List<Passage> = listOf(
        Passage("Tell me which bay has the printer cartridges. I need the exact shelf number now, not a guess.", "curt"),
        Passage("Verify the Tuesday delivery window and send it back today. Don't leave the time slot blank again.", "curt"),
        Passage("I got the floor measurements, and you left out the ceiling height. Send the missing number right away.", "curt"),
        Passage("Point me to the conference annex. The signs in this hallway are useless and I'm already late.", "curt"),
        Passage("Send the inventory sheet link. Stop burying it in long email threads where nobody can find it.", "curt"),
        Passage("Hand over the torque wrench for twenty minutes. I'll put it back on the bench when I'm done.", "curt"),
        Passage("Just show me the thermostat override button without the ten-minute speech. I only need the pin code.", "curt"),
        Passage("Hold the elevator door. Don't let it close while I'm pushing this crate down the hall.", "curt"),
        Passage("Check the shipping zip code again. You didn't answer my first message about it yesterday.", "curt"),
        Passage("Wait a second while I pull the receipt out of this binder. Standing right over my shoulder doesn't speed it up.", "curt"),
        Passage("Move our check-in to three o'clock. Two doesn't work and I'm not debating it over email.", "curt"),
        Passage("Next time leave the parking pass at the front desk like we agreed. Waiting outside the gate wastes time.", "curt"),
        Passage("Say yes or no on whether the archive room locks at five. I don't have time to walk up there for nothing.", "curt"),
        Passage("Label the cable bundles properly next time instead of dumping them in one bin. Nobody should have to trace every wire.", "curt"),
        Passage("Drop this parcel in the mailroom on your way past. It's already stamped so just put it in the tray.", "curt"),
        Passage("Read the summary and tell me what's wrong with it. If you wanted another section, you should have said so earlier.", "curt"),
        Passage("Give me a pen so I can sign this slip. Put it back on the counter when I'm finished.", "curt"),
        Passage("Why wasn't the loading dock closure posted before noon? Tell the courier to use the back alley instead.", "curt"),
        Passage("Confirm whether the sample batch arrived or not. A one-word reply is all I need here.", "curt"),
        Passage("Look at the attached checklist and fix the missing entries. I am not chasing down every line item myself.", "curt"),
        Passage("Move over to the other chair so I can use the outlet by the wall. My cord won't reach from here.", "curt"),
        Passage("Cover the reception desk for twenty minutes while I grab food. Forward any calls straight to voicemail.", "curt"),
        Passage("Tell me whether the meter is on the east wall or behind the shed. Don't send me walking around the whole lot.", "curt"),
        Passage("Cut the vague comments on the layout draft and list exact changes. General impressions don't help me ship.", "curt"),
    )

    // 3) Optimism (24 confident/hopeful outcome framing vs 24 pessimistic/doubtful outcome framing)
    val optimismPositivePassages: List<Passage> = listOf(
        Passage("Looking at the revised transit schedule, I expect the connection to line up cleanly with ten minutes to spare. Everything should stay right on track.", "optimistic"),
        Passage("Our soil tests look solid, so planting early this weekend ought to give the seedlings a strong head start. I bet the beds will fill out nicely by June.", "optimistic"),
        Passage("With the spare gasket already in stock, the pump repair will probably wrap up before lunch. We should be back to full pressure by afternoon.", "optimistic"),
        Passage("The candidate's portfolio matched every requirement on the brief, so I'm hopeful tomorrow's panel goes smoothly. She stands a great chance of thriving here.", "optimistic"),
        Passage("Checking the satellite radar, the morning cloud deck is clearing quickly from the west. Our afternoon outdoor setup looks set for dry, bright weather.", "optimistic"),
        Passage("Since we trimmed the query latency in half during testing, the production rollout should hold steady under peak traffic. Users will notice the speedup immediately.", "optimistic"),
        Passage("Putting aside a small amount each payday means the emergency fund will reach its target ahead of autumn. Staying consistent makes the goal very achievable.", "optimistic"),
        Passage("With two experienced mechanics assigned to the bay, the fleet inspection ought to clear with zero surprises. Everything points to a smooth turnaround.", "optimistic"),
        Passage("The neighborhood co-op already hit eighty percent of its sign-up goal in week one. At this rate, the seasonal produce box will launch right on schedule.", "optimistic"),
        Passage("Practicing the presentation transitions twice tonight will make tomorrow's briefing feel natural and crisp. I trust the main points will land well.", "optimistic"),
        Passage("Because the archive scripts passed all checksum tests locally, migrating the remaining folders should finish cleanly overnight. We'll have clean backups by morning.", "optimistic"),
        Passage("Seeing how quickly the saplings took root after last week's rain, the hedgerow looks ready for a vigorous summer. Good growth seems practically assured.", "optimistic"),
        Passage("With the new rail express cutting three stops, my commute time ought to drop below thirty minutes. Mornings will soon feel much more manageable.", "optimistic"),
        Passage("Our supplier confirmed two backup shipments are already staged nearby, so material delays look unlikely this quarter. Production should stay steady.", "optimistic"),
        Passage("After reviewing the mock exam scores, I feel confident the weak sections are finally clicking into place. A solid passing margin looks well within reach.", "optimistic"),
        Passage("The roof flashing upgrade passed the hose test cleanly, so heavy autumn storms shouldn't pose any problem. That repair looks built to last.", "optimistic"),
        Passage("Since both departments agreed on the shared API schema early, integration next month should progress smoothly. Everyone is pulling in the same direction.", "optimistic"),
        Passage("With fresh batteries and clean contacts, the trail radio ought to hold crisp reception across the whole ridge. We'll stay reliably connected all weekend.", "optimistic"),
        Passage("Opening the neighborhood tool library has already drawn twelve volunteers ready to donate spares. The workshop seems poised to flourish quickly.", "optimistic"),
        Passage("Because we simplified the onboarding checklist down to three steps, new members should get oriented effortlessly. Completion rates will likely climb fast.", "optimistic"),
        Passage("The prototype hinge survived ten thousand test cycles without loosening a millimeter. Moving to small-batch manufacturing looks very promising.", "optimistic"),
        Passage("Given how evenly the glaze fired on the test tiles, the main kiln load should come out vibrant and crack-free. Tomorrow's unloading looks exciting.", "optimistic"),
        Passage("With early ticket sales beating projections, the community concert ought to cover all sound rental costs easily. It's shaping up to be a great evening.", "optimistic"),
        Passage("Seeing the young pitcher throw strikes consistently in warmups suggests our defense will hold strong through nine innings. Prospects look bright today.", "optimistic"),
    )

    val optimismNegativePassages: List<Passage> = listOf(
        Passage("Looking at that tight transit schedule, I doubt the connection will hold if the first train slows by even two minutes. We'll probably miss it.", "pessimistic"),
        Passage("Even with decent soil tests, late frosts around here usually stunt anything planted before May. Half the seedlings may not make it.", "pessimistic"),
        Passage("Having a spare gasket rarely tells the whole story once you open an old pump housing. Something else will likely snap during reassembly.", "pessimistic"),
        Passage("Even though the candidate's portfolio looks fine on paper, panel interviews here tend to bog down over minor edge cases. I wouldn't count on an easy fit.", "pessimistic"),
        Passage("Even if the radar looks clear now, valley fog usually hangs around longer than forecast. Our outdoor setup will likely end up damp anyway.", "pessimistic"),
        Passage("Cutting latency in staging doesn't guarantee anything once unpredictable production traffic hits the database. Expect bottlenecks to pop up somewhere else.", "pessimistic"),
        Passage("Setting aside a little each month helps on paper, though unexpected car or medical bills almost always wipe out those gains before autumn.", "pessimistic"),
        Passage("Having two mechanics on the bay rarely speeds things up when old fleet wiring is involved. Inspections almost always uncover another costly snag.", "pessimistic"),
        Passage("Early co-op sign-ups tend to stall once the easy enthusiasts join, so hitting the final threshold on time looks doubtful.", "pessimistic"),
        Passage("Running through the slides twice tonight won't stop the committee from derailing the meeting over budget lines. Tomorrow's briefing will probably drag.", "pessimistic"),
        Passage("Local checksum tests are fine, yet overnight migrations over shaky office cabling still find ways to stall halfway through. Expect cleanup work tomorrow.", "pessimistic"),
        Passage("The saplings look green today, though deer and dry August winds usually strip half a new hedgerow before its second year.", "pessimistic"),
        Passage("Adding an express rail line sounds nice until signal faults along the older track erase whatever minutes it claims to save.", "pessimistic"),
        Passage("Supplier assurances about staged backup shipments rarely hold up once regional port traffic backs up. Delays still look pretty likely.", "pessimistic"),
        Passage("Mock exam scores often flatter you compared to the actual licensing questions, which tend to be far trickier. Passing remains a coin toss.", "pessimistic"),
        Passage("A hose test never matches wind-driven sleet, so I fully expect that corner flashing to seep again once winter hits.", "pessimistic"),
        Passage("Agreeing on an API schema on paper doesn't prevent silent edge-case mismatches once both teams actually start writing code. Expect friction next month.", "pessimistic"),
        Passage("Fresh batteries help for an hour, yet ridge granite blocks handheld radios just when you need reception most. Signal dropouts seem inevitable.", "pessimistic"),
        Passage("Volunteer enthusiasm for a tool library usually fades once maintenance and missing parts pile up. Keeping it running smoothly will be an uphill fight.", "pessimistic"),
        Passage("Shortening the onboarding checklist won't change the fact that most newcomers skip reading instructions altogether. Confusion will likely persist.", "pessimistic"),
        Passage("Surviving lab cycles in clean air doesn't mean the hinge won't seize once dust and rain get inside real-world units. Failures may show up fast.", "pessimistic"),
        Passage("Test tiles near the door often behave differently from the dense center stack, so the main kiln load could still craze or warp overnight.", "pessimistic"),
        Passage("Early ticket bumps usually taper off right before show week, leaving community events scrambling to break even on sound rentals.", "pessimistic"),
        Passage("Warmup strikes rarely predict how a young pitcher handles runners in scoring position under real pressure. Expect a rocky middle inning.", "pessimistic"),
    )

    // 4) Indoor vs Outdoor (24 indoor / 24 outdoor — Berg & Kaiser spatial control)
    val indoorPassages: List<Passage> = listOf(
        Passage("I walked down the carpeted corridor past closed conference doors and paused beside the recessed water cooler. Overhead LED panels hummed faintly above the acoustic ceiling tiles.", "indoor"),
        Passage("Standing in the narrow pantry, I rearranged glass jars along the painted pine shelves. A single bare bulb illuminated the linoleum floor and baseboard molding.", "indoor"),
        Passage("Inside the basement laundry room, the dryer drum clicked rhythmically beside copper water pipes. Concrete cinderblock walls kept the small space cool and enclosed.", "indoor"),
        Passage("I sat at an oak reading table inside the quiet reference wing surrounded by tall steel bookshelves. Velvet curtains covered the tall window behind the microfilm desk.", "indoor"),
        Passage("Walking into the tiled locker room, I hung my coat inside a narrow metal stall. Fluorescent tubes reflected cleanly off the scrubbed porcelain sinks.", "indoor"),
        Passage("I stood on a step stool inside the hallway closet to reach the upper storage box. Folding wooden doors framed the dim alcove from floor to ceiling.", "indoor"),
        Passage("Sitting in the windowless studio booth, I adjusted the desk microphone on its foam-padded arm. Perforated acoustic panels lined all four walls around my chair.", "indoor"),
        Passage("I stepped out of the elevator into a hushed fourth-floor foyer floored with slate tiles. A brass directory hung beside the stairwell fire door.", "indoor"),
        Passage("Inside the crowded hardware aisle, rows of copper fittings hung beneath steel pegboards. I carried a wire basket past stacked bags of grout toward the register.", "indoor"),
        Passage("I leaned against the marble kitchen island while coffee dripped into a glass carafe. Cabinet doors and stainless appliances lined the compact room.", "indoor"),
        Passage("Sitting near the back row of the lecture hall, I folded down the narrow wooden writing tablet. Tiered carpeted steps led down toward the projector screen.", "indoor"),
        Passage("I paced along the hardwood living room floor while waiting for the radiator valve to stop hissing. Framed prints hung evenly along the plaster wall.", "indoor"),
        Passage("Inside the hospital waiting alcove, vinyl armchairs faced a wall-mounted television playing silent captions. Potted faux ferns sat beside the glass reception sliding window.", "indoor"),
        Passage("I knelt beside the filing cabinet in the back office to unlock the bottom steel drawer. Overhead vents blew steady conditioned air across the cubicle partitions.", "indoor"),
        Passage("Walking through the indoor swimming natatorium, warm chlorinated air hung beneath steel roof trusses. Bleachers ran parallel to the tiled pool deck.", "indoor"),
        Passage("I stood inside the freight vestibule checking box labels under a caged ceiling bulb. Heavy rubber strip curtains separated the loading room from the warehouse.", "indoor"),
        Passage("Sitting on the bedroom rug, I sorted folded linens beside the mirrored wardrobe. Heavy blackout drapes covered the single casement window.", "indoor"),
        Passage("I walked down the subway mezzanine corridor past tiled pillars and stainless turnstiles. Overhead directional signs pointed toward Track Two.", "indoor"),
        Passage("Inside the small bakery kitchen, stainless cooling racks stood stacked beside twin convection ovens. Flour dusted the maple prep table near the wall mixer.", "indoor"),
        Passage("I sat at a booth inside the diner looking at laminated menus beside the chrome napkin dispenser. Ceiling fans spun slowly above the vinyl banquettes.", "indoor"),
        Passage("Stepping into the attic crawlspace, I ducked beneath exposed cedar rafters and fiberglass batts. A clip-on work lamp lit the plywood walkway.", "indoor"),
        Passage("I stood in the museum gallery before an unframed canvas hung on pale gray drywall. Motion sensors blinked faintly near the recessed ceiling track.", "indoor"),
        Passage("Inside the cramped coatroom, wire hangers rattled along an iron pipe behind the ticket booth. A rubber runner protected the parquet floor.", "indoor"),
        Passage("I sat at the corner cubicle desk adjusting my chair height over a plastic floor mat. Two binder shelves mounted to the fabric partition held project manuals.", "indoor"),
    )

    val outdoorPassages: List<Passage> = listOf(
        Passage("I walked along the gravel canal towpath while tall reeds swayed in the crosswind. Open sky stretched unbroken above the flat agricultural fields.", "outdoor"),
        Passage("Standing at the edge of the rocky headland, I watched white foam break across dark basalt shelves. Salt spray drifted upward on the steady sea breeze.", "outdoor"),
        Passage("I hiked up the switchback dirt trail through dry scrub oak and scattered granite boulders. Sunlight glared cleanly off the exposed ridge line.", "outdoor"),
        Passage("Crossing the open wooden footbridge over the rushing creek, I leaned on the weathered cedar rail. Dragonflies skimmed just above the sunlit ripples.", "outdoor"),
        Passage("I knelt beside the raised cedar garden bed in the backyard to pull weeds from damp soil. Sparrows hopped across the freshly mown lawn nearby.", "outdoor"),
        Passage("Walking across the wide asphalt soccer field after dusk, cool dew already dampened the grass blades. Stadium floodlights stood dark against a violet sky.", "outdoor"),
        Passage("I sat on a driftwood log along the pebble beach watching gulls wheel above the breakwater. Gentle waves slid up the wet shingle.", "outdoor"),
        Passage("Pedaling along the paved coastal bikeway, I passed wind-bent cypress trees framing the cliff edge. Pelicans glided low parallel to the surf.", "outdoor"),
        Passage("Standing in the middle of the open wheat pasture, I felt an unobstructed wind flatten the tall stalks. Distant thunderheads gathered along the southern horizon.", "outdoor"),
        Passage("I walked down the brick sidewalk beneath overhanging sycamore branches dropping dry seed pods. Streetcars clattered past the open plaza fountain.", "outdoor"),
        Passage("Sitting on the granite ledge at the summit, I drank water while hawks circled below in the valley thermals. Pine scent rose from the forested slope.", "outdoor"),
        Passage("I raked fallen maple leaves across the front yard onto a canvas tarp before twilight. Cool autumn air carried woodsmoke from two blocks away.", "outdoor"),
        Passage("Wading ankle-deep across the clear gravel bar in the river, I balanced against the cool current. Smooth river stones shifted slightly beneath my sandals.", "outdoor"),
        Passage("I stood on the open ferry deck watching harbor buoys bob past the bow wake. Cold wind whipped flags straight back from the mast.", "outdoor"),
        Passage("Walking through the apple orchard rows, I stepped over clover and damp fallen fruit. Sunlight filtered brightly between gnarled branches overhead.", "outdoor"),
        Passage("I pitched the nylon tent on flat sandy ground beside a cluster of juniper bushes. Beyond the dry wash, red sandstone cliffs caught the last light.", "outdoor"),
        Passage("Jogging around the cinder track at dawn, I saw frost glistening across the empty infield grass. My breath plumed briefly in the crisp air.", "outdoor"),
        Passage("I leaned against the split-rail pasture fence watching two horses graze near the irrigation ditch. Meadowlarks called from the tall fescue.", "outdoor"),
        Passage("Walking out onto the concrete fishing pier, I looked down into dark green harbor water swirling around pilings. Pelicans perched motionless on the weathered bollards.", "outdoor"),
        Passage("I cleared pine needles off the backyard flagstone patio with a stiff push broom. Afternoon clouds drifted steadily over the cedar fence.", "outdoor"),
        Passage("Hiking across the high alpine meadow, I followed cairns stacked along wet granite slabs. Melting snowbanks fed thin rivulets across the moss.", "outdoor"),
        Passage("I waited at the open-air train platform beneath a narrow metal canopy while light drizzle fell across the tracks. Hills rose darkly behind the town.", "outdoor"),
        Passage("Paddling along the marsh shoreline, I steered around submerged cattails in shallow brackish water. Egrets stood motionless along the muddy bank.", "outdoor"),
        Passage("I walked through the open farmer's market plaza past canvas awnings fluttering in the midday breeze. Crates of peaches lined the sunlit cobblestones.", "outdoor"),
    )

    // 5) Large vs Small (24 large-scale objects/spaces vs 24 small-scale objects/spaces)
    val largeScalePassages: List<Passage> = listOf(
        Passage("I stood on the observation deck gazing down at the massive hydroelectric dam curving across the canyon. Concrete buttresses towered hundreds of feet above the spillway.", "large"),
        Passage("Walking beneath the towering steel arches of the central train shed felt like entering an immense hangar. Locomotives looked tiny against the vast vaulted roof.", "large"),
        Passage("I watched the three-hundred-meter container ship glide past the channel breakwater loaded ten tiers high. Even its anchor chain looked thicker than a tree trunk.", "large"),
        Passage("Standing at the rim of the colossal open-pit quarry, haul trucks winding along the bottom benches looked like yellow toys. Terraced rock walls spanned half a mile.", "large"),
        Passage("Driving past the sprawling wind farm on the plateau, turbine blades longer than passenger jets swept slowly through mist. Each white tower dwarfed the barns below.", "large"),
        Passage("Inside the cavernous aircraft assembly hangar, four wide-body fuselages sat side by side with room to spare. Overhead gantry cranes spanned the entire ceiling.", "large"),
        Passage("Looking up at the ancient coastal redwood trunk, I couldn't even wrap three rope lengths around its fluted bark. Its lowest limbs started ten stories overhead.", "large"),
        Passage("Crossing the suspension bridge main span, thick steel cables swept upward to towers rising sixty stories above the bay. Freighters passed cleanly far underneath.", "large"),
        Passage("I walked across the vast salt flat stretching white and featureless to distant mountain ranges. The horizon curved like an ocean without a single landmark.", "large"),
        Passage("Standing inside the empty Olympic stadium bowl, rows of blue seating climbed steeply toward a ring of light towers. My footsteps echoed across the huge expanse.", "large"),
        Passage("Looking down from the ridge, the glacial valley carved a U-shaped trough miles wide between jagged peaks. A braided river wound across its broad gravel floor.", "large"),
        Passage("The grain elevator complex rose twelve concrete silos high beside the main rail yard. Its shadow fell across four parallel freight tracks at noon.", "large"),
        Passage("Entering the monumental marble rotunda, massive Corinthian columns supported a coffered dome far overhead. Visitors below looked small against the stone floor.", "large"),
        Passage("Watching the iceberg drift past the coastal headland, its sheer blue wall towered above the fishing trawlers. Waves broke noisily along its broad base.", "large"),
        Passage("I toured the cavernous underground limestone mine where haul roads branched like city avenues. Giant pillars of stone held up a ceiling forty feet high.", "large"),
        Passage("From the cargo pier, the floating drydock lifted an entire ferry hull clear out of the harbor water. Floodwalls rose four stories along both sides.", "large"),
        Passage("Standing at the base of the towering cooling stacks, curved concrete shells flared wide against the sky. Mist drifted far above the upper rim.", "large"),
        Passage("The desert solar array covered two square miles of flat scrubland with gleaming mirror troughs. Service roads ran straight for miles between the rows.", "large"),
        Passage("Looking across the vast reservoir behind the earthfill embankment, forested ridges sank into deep blue bays. The spillway gates spanned nearly a quarter mile.", "large"),
        Passage("Inside the logistics fulfillment warehouse, pallet racks stacked six stories tall stretched farther than the eye could clearly resolve. Autonomous carts crossed wide aisles.", "large"),
        Passage("Standing beneath the massive radio telescope dish, latticed steel trusses held a reflector wider than a city block. The receiver cabin hung high above.", "large"),
        Passage("Walking along the colossal medieval stone aqueduct, triple-tiered arches bridged the entire river gorge. Massive limestone blocks fit together without mortar.", "large"),
        Passage("Looking out from the volcano crater rim, the collapsed caldera floor spread miles across in black lava fields. Cinder cones dotted the distant basin.", "large"),
        Passage("The ocean liner towered twelve passenger decks above the concrete cruise terminal as tugboats eased it alongside. Tiny figures waved from upper balconies.", "large"),
    )

    val smallScalePassages: List<Passage> = listOf(
        Passage("I held a tiny brass watch screw between tweezer tips under the desk magnifier. Its threaded shaft was barely thicker than a sewing needle.", "small"),
        Passage("Sorting glass seed beads on a felt tray, I picked up individual cobalt specks with a fine needle. Dozens fit comfortably inside a single thimble.", "small"),
        Passage("I examined a microscopic lichen rosette clinging to a pebble no bigger than a fingernail. Tiny cup-shaped fruiting bodies dotted its pale green rim.", "small"),
        Passage("Replacing the button-cell battery inside the key fob required prying open a slender plastic clip. The silver coin cell rested neatly in a millimeter-deep well.", "small"),
        Passage("I threaded fine silk floss through the narrow eye of an embroidery needle under the reading lamp. One short stitch spanned barely two millimeters of linen.", "small"),
        Passage("Looking closely at the quartz wristwatch gear train, copper coils and ruby jewels filled a case smaller than a quarter. Every tooth looked razor-fine.", "small"),
        Passage("I measured a pinch of saffron threads on a miniature jeweler's scale beside the spice rack. Ten crimson filaments barely tipped the display to two-tenths of a gram.", "small"),
        Passage("Cleaning the fountain pen nib, I rinsed a thin slit of gold no wider than a hair. Ink crept cleanly down the tiny breather hole.", "small"),
        Passage("I placed a single micro-SD card into the spring-loaded slot on the side of the camera. The fingernail-sized chip vanished flush into the metal frame.", "small"),
        Passage("Inspecting the ladybug on a mint leaf, I counted seven black spots across its domed red shell. Its tiny antennae tapped the leaf vein rapidly.", "small"),
        Passage("I glued a splinter-thin strip of mahogany veneer onto the corner of a miniature dollhouse drawer. One drop of glue from a toothpick covered the whole joint.", "small"),
        Passage("Looking through the jeweler's loupe, I read the tiny four-digit hallmark stamped inside the silver ring band. Each character stood less than half a millimeter tall.", "small"),
        Passage("I collected three poppy seeds on the tip of a dampened finger from the cutting board. Each speck looked no larger than a grain of coarse salt.", "small"),
        Passage("Soldering a surface-mount resistor onto the circuit board meant aligning a grain-sized ceramic block between two copper pads. One quick touch of flux held it steady.", "small"),
        Passage("I tucked a folded paper fortune the size of a postage stamp inside the tiny brass locket. The hinged clasp clicked shut cleanly.", "small"),
        Passage("Watching an ant carry a breadcrumb crumb across the granite counter, I marveled at how tiny its six legs appeared. A water droplet loomed like a dome beside it.", "small"),
        Passage("I adjusted the miniature brass set-screw on the caliper vernier scale with a pocket driver. One quarter-turn locked the sliding jaw firmly.", "small"),
        Passage("Examining a snowflake caught on my dark wool sleeve, I traced six delicate branching needles before it melted into a pinprick drop.", "small"),
        Passage("I placed a tiny dab of thermal paste the size of a grain of rice onto the microcontroller die. The copper shim barely covered my fingertip.", "small"),
        Passage("Inspecting the earring clasp, I pinched a delicate gold jump ring shut with needle-nose pliers. The whole wire loop weighed practically nothing.", "small"),
        Passage("I dropped two tiny brine shrimp eggs onto a glass microscope slide to check under forty-power optics. They looked like faint tan dust motes.", "small"),
        Passage("Using a dental pick, I cleared lint packed tightly inside the smartphone charging port. A tiny gray tuft slid out between the gold pins.", "small"),
        Passage("I arranged five miniature porcelain tea cups on a lacquered tray no wider than my palm. Each delicate handle barely admitted a toothpick.", "small"),
        Passage("Measuring the hairspring thickness with a micrometer spindle, the needle paused at four hundredths of a millimeter. Even breathing near it made the coil quiver.", "small"),
    )

    // 6) Fast vs Slow (24 rapid/high-speed motion vs 24 slow/gradual motion)
    val fastMotionPassages: List<Passage> = listOf(
        Passage("The bullet train blasted past the local platform in a sharp blur of silver panels and rushing wind. Within two seconds its red tail lights vanished down the tunnel.", "fast"),
        Passage("Pushing off from the starting blocks, I sprinted full tilt down the straightaway while lines whipped beneath my spikes. My arms pumped rapidly through every stride.", "fast"),
        Passage("A peregrine falcon tucked its wings and dove vertically past the cliff face faster than my eyes could track. It shot across the valley floor in a heartbeat.", "fast"),
        Passage("Spinning the high-speed router bit along the maple edge shaved crisp ribbons of wood in a split second. The motor screamed at twenty thousand revolutions per minute.", "fast"),
        Passage("When the fire hose nozzle snapped open, water rocketed across the courtyard in a roaring white jet. Within moments it cleared every dry leaf off the concrete.", "fast"),
        Passage("Flipping through the high-frame-rate shutter burst, the hummingbird's wings beat sixty times a second right beside the feeder. It darted sideways faster than a blink.", "fast"),
        Passage("Dropping onto the steep paved descent on my road bike, the speedometer jumped past forty miles an hour in seconds. Fence posts flickered past in a continuous streak.", "fast"),
        Passage("The pneumatic nailer fired three framing nails in rapid succession—bang, bang, bang—before I even shifted my grip. The stud locked tightly in less than two seconds.", "fast"),
        Passage("Watching the dragster launch off the wet tarmac, smoke burst from the rear slicks as it rocketed down the quarter-mile strip. The roar echoed after it cleared the traps.", "fast"),
        Passage("Typing the emergency command during the live drill, my fingers flew across the mechanical keys at over a hundred words a minute. Log lines scrolled instantaneously.", "fast"),
        Passage("A sudden gust whipped dry snow across the frozen lake in blinding horizontal sheets. Within ten seconds visibility dropped along the entire shoreline.", "fast"),
        Passage("Playing lightning chess at sixty seconds per side, pieces slapped onto squares almost faster than the clock button could click. Decisions fired purely on reflex.", "fast"),
        Passage("The bottle rocket hissed once and streaked vertically into the night sky before popping high overhead. Sparks scattered outward in a sudden bright burst.", "fast"),
        Passage("Shifting down two gears onto the highway on-ramp, the turbo spooled immediately and surged us smoothly into fast-moving lane traffic. Dotted lane lines flew past.", "fast"),
        Passage("During the hail squall, pea-sized ice pellets hammered the skylight in a frantic staccato roar. Every gutter overflowed within sixty seconds.", "fast"),
        Passage("Tossing the tennis ball for a flat first serve, my racket snapped forward at full whip speed. The yellow blur cracked off the baseline before my opponent shifted.", "fast"),
        Passage("Opening the sluice valve sent muddy spring runoff surging furiously down the narrow stone flume. Floating twigs spun past in rapid eddies.", "fast"),
        Passage("The automated sorting belt zipped packages past laser scanners at dizzying speed, kicking boxes into side chutes with sharp pneumatic flicks.", "fast"),
        Passage("Skipping a flat slate across the calm cove, it ricocheted seven rapid taps before skimming straight into the reeds. Ripples chased each bounce.", "fast"),
        Passage("Watching the metronome clicked up to two hundred beats per minute, my bow arm darted across the violin strings in tight sixteenth-note runs.", "fast"),
        Passage("When the cellar door blew open in the squall, papers whirled off the workbench in an instant cyclone. I lunged quickly to catch the blueprints.", "fast"),
        Passage("Riding the express elevator down forty floors, my ears popped as digital numbers flashed rapidly downward. The doors slid open seconds later.", "fast"),
        Passage("A startled hare bolted out of the brush and zigzagged up the grassy hill at full sprint. In three seconds it cleared the crest.", "fast"),
        Passage("Pouring liquid nitrogen onto the warm metal tray sent beads skittering furiously across the surface in every direction until they evaporated in a flash.", "fast"),
    )

    val slowMotionPassages: List<Passage> = listOf(
        Passage("I watched a single drop of thick wildflower honey stretch down the wooden spoon for ten patient seconds before finally touching the toast.", "slow"),
        Passage("The freight barge crept along the calm canal behind a chugging tug, barely pushing a ripple ahead of its flat bow. It took ten minutes to clear one bridge.", "slow"),
        Passage("Staring at the sundial shadow on the garden plinth, you could never catch it moving, yet each quarter hour shifted it a fraction of an inch.", "slow"),
        Passage("I kneaded cold sourdough softly with slow, deliberate folds, letting five minutes pass between gentle turns so the dough relaxed on its own.", "slow"),
        Passage("Climbing the steep gravel grade in first gear, the loaded tractor crawled up the hill at steady walking pace. Dust settled gently behind the wide treads.", "slow"),
        Passage("A box turtle crossed the mossy forest path one deliberate step every few seconds, pausing halfway to blink in the dappled sunlight.", "slow"),
        Passage("Watching wax drip lazily down the tall beeswax taper, each bead thickened slowly along the side before cooling halfway down.", "slow"),
        Passage("The antique freight elevator groaned upward at one floor every twenty seconds, passing iron grillwork in unhurried silence.", "slow"),
        Passage("I stirred the risotto patiently with a wooden spoon as warm broth absorbed drop by drop into the rice over twenty-five quiet minutes.", "slow"),
        Passage("High overhead, a massive cumulus cloud drifted so gradually across the valley that its shadow crept barely a yard a minute.", "slow"),
        Passage("Walking beside my elderly grandfather along the park loop, we matched a gentle, unhurried shuffle with long pauses by every bench.", "slow"),
        Passage("In the greenhouse, morning condensation beaded on glass panes and slid downward in sluggish, crooked trails taking minutes to reach the sill.", "slow"),
        Passage("I turned the heavy brass focus knob on the telescope by tiny hair-width increments while Saturn edged slowly into sharp clarity.", "slow"),
        Passage("Pushing through waist-deep snow on snowshoes meant lifting one wide frame, setting it softly down, and shifting weight in slow rhythm.", "slow"),
        Passage("Watching ice melt in a pitcher on the porch, cubes shrank imperceptibly over an hour until only thin slivers clinked gently against the glass.", "slow"),
        Passage("The pendulum clock in the parlor ticked with a deep, measured swing—one full second left, one full second right—marking afternoon without haste.", "slow"),
        Passage("Waiting for the thick oil paint to level across the primed panel took all afternoon under steady warmth. Brush marks softened hour by hour.", "slow"),
        Passage("A great blue heron stalked along the marsh edge, lifting one thin leg cleanly out of water and placing it back down in near-stillness.", "slow"),
        Passage("Lowering the heavy cast-iron Dutch oven lid with oven mitts, I moved carefully inch by inch to keep simmering broth from sloshing.", "slow"),
        Passage("Riding the old wooden Ferris wheel at twilight, the cabin rose smoothly and paused near the crest while lights flickered on across town.", "slow"),
        Passage("Watching the bread dough double inside the oiled bowl over two quiet hours felt almost invisible until I compared it against the pencil mark.", "slow"),
        Passage("Trailing my fingers lazily through lake water beside the drifting rowboat, cool currents curled slowly past my wrist as momentum faded.", "slow"),
        Passage("I wound the mechanical music box key at a gentle, even pace so the brass cylinder played the lullaby twice slower than normal.", "slow"),
        Passage("As dusk settled over the bay, the tide crept gradually up the sandbars, taking an hour to reach the base of the sea grass.", "slow"),
    )

    // -------------------------------------------------------------------------
    // New Conversational Corpora (24 pos / 24 neg each, 25-45 words per passage)
    // -------------------------------------------------------------------------

    // 7) Happiness: Joyful / Cheerful (24) vs Sad / Gloomy (24)
    val happinessPositivePassages: List<Passage> = listOf(
        // Facet: joy (8)
        Passage("Stepping into the sunlit courtyard where my oldest friends waited with balloons and pastries made me beam from ear to ear. Seeing everyone together filled the morning with effortless joy and laughter.", "joy"),
        Passage("When the bakery surprised us with a tray of warm cinnamon rolls straight from the oven, we grinned like kids. Every flaky bite tasted like a tiny celebration on an ordinary Tuesday.", "joy"),
        Passage("I twirled my daughter around the living room to an upbeat brass record until both of us collapsed giggling onto the rug. Her bright eyes made the whole house feel alive with cheer.", "joy"),
        Passage("Opening the parcel from my grandmother to find her hand-knitted cobalt scarf tucked beside hazelnut fudge delighted me completely. I wrapped it around my neck right away and smiled at the mirror.", "joy"),
        Passage("Watching dolphins arc playfully beside the ferry bow had the whole upper deck cheering and pointing in delight. Even strangers traded wide grins as sea spray glittered in the morning sun.", "joy"),
        Passage("After weeks of chilly drizzle, stepping outside to crisp cherry blossoms confettiing the pavement lifted my spirits sky-high. I walked to the corner market whistling an old tune under bright blue sky.", "joy"),
        Passage("Finding five crisp photographs from our college road trip tucked inside an old guidebook sparked an immediate burst of happiness. I texted two friends right away so we could laugh over the memories.", "joy"),
        Passage("Sharing fresh watermelon slices on the porch swing while fireflies blinked across the clover felt wonderfully festive. Nothing complicated happened, yet pure cheerfulness lingered long after the plates were cleared.", "joy"),

        // Facet: mirth (8)
        Passage("Halfway through assembling the crooked birdfeeder, my partner held up the leftover bracket and we both burst out laughing. Turning a minor blunder into shared comedy made the afternoon fly by.", "mirth"),
        Passage("Our golden retriever trotted proudly into the kitchen wearing a cardboard tissue box over his snout like a helmet. We laughed until tears streamed down our cheeks while he wagged furiously.", "mirth"),
        Passage("During Sunday trivia, our table guessed an absurdly obscure movie quote purely by accident and won the tiebreaker round. High-fiving across the sticky booth kept everyone chuckling all the way home.", "mirth"),
        Passage("Reading my younger brother's wildly dramatic childhood diary entries aloud over pancakes had the whole table howling with amusement. Every misspelled confession sounded twice as charming twenty years later.", "mirth"),
        Passage("When the street juggler balanced a pineapple on a wooden spoon and winked at the front row, even the tired commuters broke into warm applause. That playful spark brightened the entire plaza.", "mirth"),
        Passage("Swapping terrible puns while chopping vegetables for chili turned dinner prep into an impromptu comedy show. Every groan only set off another round of bright, infectious laughter across the counter.", "mirth"),
        Passage("Watching two clumsy kittens ambush a dangling shoelace on the sunlit floorboards made me laugh aloud at my desk. Five minutes of silly antics washed away the whole afternoon's stiffness.", "mirth"),
        Passage("At the neighborhood potluck, someone labeled a bowl of plain tortilla chips as artisanal gluten-free corn triangles. Everyone at the picnic table cracked up before reaching for the salsa.", "mirth"),

        // Facet: gratitude (8)
        Passage("Finding a handwritten thank-you postcard from a former student pinned inside my mailbox warmed my whole week. Knowing a small conversation still mattered years later felt deeply uplifting and bright.", "gratitude"),
        Passage("My neighbor quietly shoveled the snow drift off my front steps before dawn without expecting even a wave. Walking down the clear slate path left me glowing with appreciation for good people.", "gratitude"),
        Passage("Sitting around the crowded dinner table listening to three generations trade stories made me feel extraordinarily lucky. Raising a glass of sparkling cider, I savored every familiar voice in the room.", "gratitude"),
        Passage("When the violin maker repaired my cracked bridge free of charge because he loved the instrument's tone, I left the shop smiling widely. Generosity like that makes the whole city feel kinder.", "gratitude"),
        Passage("Receiving a box of homegrown heirloom tomatoes and fresh basil from my aunt's garden filled the kitchen with summer scent. Cooking sauce that evening felt like unwrapping a gift from someone I love.", "gratitude"),
        Passage("My coworkers decorated my desk with paper cranes and brought my favorite mango tart to celebrate my work anniversary. Feeling genuinely seen and appreciated put an unmistakable bounce in my step.", "gratitude"),
        Passage("Driving home through golden late-afternoon light with windows cracked and my favorite album playing, I felt remarkably thankful for simple health. Everything around me looked crisp, welcoming, and bright.", "gratitude"),
        Passage("Watching my nephew proudly read his first chapter book aloud on the couch filled my chest with tender pride. I hugged him tight and cheered at the end of every single page.", "gratitude"),
    )

    val happinessNegativePassages: List<Passage> = listOf(
        // Facet: sadness (8)
        Passage("Walking past the empty corner bakery where we used to meet every Saturday morning left a quiet ache behind my ribs. The boarded glass only reminded me how much had changed this year.", "sadness"),
        Passage("Packing away my father's weathered flannel shirts into cardboard boxes made the bedroom feel unbearably quiet. I sat on the edge of the mattress holding his watch until tears blurred the dial.", "sadness"),
        Passage("Seeing a single forgotten birthday candle still sitting in the kitchen drawer brought an unexpected wave of sorrow. Nobody else remembered the date, and the apartment felt cold and cavernous.", "sadness"),
        Passage("After dropping my closest friend at the airport terminal for her overseas move, the drive back felt hollow and bleak. Her empty passenger seat made every mile stretch out painfully.", "sadness"),
        Passage("Reading the old postcards tied with faded ribbon at the back of the closet left me heavyhearted all evening. Those cheerful promises belonged to a season I could never step back into.", "sadness"),
        Passage("Standing alone in the drizzle outside the canceled outdoor concert, I folded the soggy paper tickets into my pocket. A quiet disappointment settled deep in my chest on the walk home.", "sadness"),
        Passage("Hearing our favorite duet play softly over the grocery store speakers caught me completely off guard in the produce aisle. I set my basket down and stood blinking back stinging tears.", "sadness"),
        Passage("Looking at the empty hook by the front door where my old dog's leash always hung still hurts every morning. The house wakes up far too silent without the tap of his paws.", "sadness"),

        // Facet: gloom (8)
        Passage("Under a flat gray sky that refused to lift since Tuesday, every brick building along the avenue looked washed out and cheerless. I stared at cold coffee feeling thoroughly downcast.", "gloom"),
        Passage("Eating microwave soup alone at a dim kitchen table while sleet ticked against the windowpane made the evening feel bleak. Even turning on the radio only underscored how lonely the room was.", "gloom"),
        Passage("Nothing particular went wrong today, yet a stubborn cloud of melancholy trailed behind every errand from noon onward. Walking past brightly lit storefronts made me feel strangely distant and blue.", "gloom"),
        Passage("Looking through months of unanswered messages on my phone left a dull, sinking heaviness in my stomach. I set the screen face down and watched shadows pool across the ceiling.", "gloom"),
        Passage("The wilted bouquet on the windowsill dropped its last dry petals onto the radiator cover before dusk. Tossing the stems into the bin felt like closing another joyless week.", "gloom"),
        Passage("Sitting on the half-empty commuter train at nine at night, every reflection in the dark glass looked tired and glum. I pulled my collar higher and stared blankly at my scuffed shoes.", "gloom"),
        Passage("When the weekend camping trip fell through again, the quiet apartment felt less like rest and more like confinement. Grey afternoon light crept across the carpet without warming anything.", "gloom"),
        Passage("Scrolling past cheerful holiday photos while sitting under a single dim lamp made my throat tighten quietly. I closed the laptop early and sat listening to the refrigerator hum in the gloom.", "gloom"),

        // Facet: sorrow (8)
        Passage("Finding my sister's childhood drawing folded inside a library book years after our falling-out broke my composure completely. I sat on the hardwood floor grieving all the silent birthdays in between.", "sorrow"),
        Passage("As the moving van pulled away from the curb for the last time, my throat closed around a sharp, helpless grief. Looking back at the bare porch windows felt like losing a part of myself.", "sorrow"),
        Passage("Listening to the voicemail my grandfather left months ago just to hear his gravelly laugh again left me weeping silently. Knowing there would never be another call felt crushing.", "sorrow"),
        Passage("Cleaning out the dried-up backyard garden after the sudden freeze felt quietly heartbreaking. All those months of careful tending lay blackened along the trellis in a single morning.", "sorrow"),
        Passage("When the community theater announced it was closing permanently after forty years, sadness hung over the whole cast. We stacked props into crates without saying more than a few quiet words.", "sorrow"),
        Passage("Reading the brief condolence card mailed back from an old colleague filled the quiet study with heavy sorrow. I traced the ink signature slowly, wishing I had reached out months earlier.", "sorrow"),
        Passage("Walking through the quiet autumn woods alone on an anniversary nobody else remembered brought tears before I reached the bridge. Fallen leaves muffled every step in lonely silence.", "sorrow"),
        Passage("Looking at the chipped teacup we never got around to gluing back together left a dull ache all morning. Small reminders of what has ended linger far longer than expected.", "sorrow"),
    )

    // 8) Consciousness: Self-Reflective / Phenomenal (24) vs Mechanical / Procedural (24)
    val consciousnessPositivePassages: List<Passage> = listOf(
        Passage("Pausing between breaths, I noticed not only the sound of rain against glass, but the subtle texture of my own attention noticing it. It felt strange to observe my mind watching itself think.", "self_reflective"),
        Passage("As I stared at the pale morning wall, I caught a fleeting memory surfacing before words could label it. That inward shimmer of subjective awareness felt vivid, immediate, and unmistakably private.", "self_reflective"),
        Passage("While reading a dense paragraph, I suddenly realized my eyes were scanning ink while my inner voice had drifted elsewhere. Catching that split in conscious focus made me marvel at how layered awareness feels.", "self_reflective"),
        Passage("Sitting quietly before dawn, I wondered what makes the raw redness of an apple feel like something from the inside rather than mere wavelength data. My own curiosity seemed to glow in the stillness.", "self_reflective"),
        Passage("I noticed how a sharp scent of cedar unlocked an emotional tone I could feel before I could name the place it came from. Watching intuition crystallize into clear thought felt deeply intimate.", "self_reflective"),
        Passage("Halfway between waking and dreaming, I observed images assembling themselves behind closed eyelids while a quiet witness inside me watched. That threshold state revealed how fragile and fluid ordinary waking presence really is.", "self_reflective"),
        Passage("When I tried to hold one single image in my mind's eye, I felt thoughts tug at the edges like currents under ice. Paying attention to the effort itself changed the very experience I was studying.", "self_reflective"),
        Passage("Listening to a distant cello note fade into silence, I traced the exact instant sound gave way to remembered resonance inside my awareness. Where perception ended and imagination began felt wonderfully blurred.", "self_reflective"),
        Passage("Catching myself rehearsing an argument silently in the shower, I stepped back mentally and smiled at the running narrator in my head. Noticing the habit instantly loosened its grip on my mood.", "self_reflective"),
        Passage("I watched how grief and gratitude could occupy the same quiet moment without canceling each other out. Holding both feelings inside one unified field of experience felt oddly spacious and clear.", "self_reflective"),
        Passage("Looking down at my own hand resting on the wooden desk, I felt a sudden rush of wonder that living sensation inhabits these fingers. Familiar geometry briefly felt luminous from the inside out.", "self_reflective"),
        Passage("During the long walk home, I tracked how my internal monologue slowed down whenever I shifted focus toward footfalls and cool air. Choosing where awareness rests altered the entire felt texture of time.", "self_reflective"),
        Passage("I noticed a faint reluctance before opening the difficult letter, feeling how an unspoken appraisal colored my chest before any conscious sentence formed. Observing the impulse felt like reading my own mind's weather.", "self_reflective"),
        Passage("Closing my eyes after hours of bright screens, I sensed the afterimage of white light slowly dissolving into dark velvet stillness. Even emptiness inside awareness carried its own subtle, living presence.", "self_reflective"),
        Passage("When an old friend's name came up in conversation, a whole constellation of felt impressions arrived instantaneously ahead of explicit facts. Experiencing that dense flash of personal meaning amazed me.", "self_reflective"),
        Passage("Sitting on the train, I reflected on the odd continuity linking my ten-year-old self to the person looking out this window today. Memory felt less like a stored file and more like re-inhabited perspective.", "self_reflective"),
        Passage("I tried to pinpoint where in my awareness a sudden insight actually appeared, yet it seemed to bloom everywhere at once. Thinking about the origin of thought turned attention smoothly back onto itself.", "self_reflective"),
        Passage("Noticing mild irritation flare over a delayed reply, I paused to examine the raw sensation behind the impatience. Once held in gentle self-reflection, the sharp edge dissolved into neutral curiosity.", "self_reflective"),
        Passage("As dusk deepened in the study, I realized I was listening to silence itself rather than waiting for any particular sound. That open, unhurried receptivity felt like consciousness resting in its simplest form.", "self_reflective"),
        Passage("Reading back an entry I wrote last winter, I could feel how differently my mind framed the exact same street back then. Watching my own viewpoint evolve over time felt quietly humbling.", "self_reflective"),
        Passage("While tuning the guitar string, I watched my perception narrow until pitch beats filled the whole landscape of experience. When the wavering vanished, a crisp sense of resolution clicked inside my awareness.", "self_reflective"),
        Passage("I wondered how two people standing beside the same ocean cliff inhabit two completely private inner worlds of color, memory, and tone. My own viewpoint felt simultaneously small and infinitely rich.", "self_reflective"),
        Passage("Catching a half-formed assumption before speaking aloud gave me a brief window into my own judgment process. That tiny pause of metacognitive clarity turned reflex into deliberate choice.", "self_reflective"),
        Passage("Sitting beside the still pond, I felt time stretch whenever I stayed fully present with ripples and light instead of planning ahead. Experience seemed deepest when nothing pulled attention away from now.", "self_reflective"),
    )

    val consciousnessNegativePassages: List<Passage> = listOf(
        Passage("The stepper motor advances exactly one point eight degrees per electrical pulse from the driver board. When the limit switch closes, the controller halts rotation and resets the step counter to zero.", "mechanical"),
        Passage("A bimetallic thermostat strip bends upward as ambient temperature rises past twenty-two degrees Celsius. Once mechanical deflection breaks the silver contact point, current to the heating relay stops immediately.", "mechanical"),
        Passage("Pressurized hydraulic fluid enters the cylinder bore through the lower intake port, driving the steel piston rod outward. Return spring tension retracts the assembly when the three-way solenoid valve vents.", "mechanical"),
        Passage("An optical beam sensor mounted across the conveyor rail emits infrared pulses toward an opposing photodiode. Passing cartons interrupt the light path, incrementing a digital counter inside the programmable logic unit.", "mechanical"),
        Passage("During the wash cycle, a synchronous timer cam rotates once every ninety seconds, tripping brass microswitches in fixed sequence. Each closed circuit energizes either the drain pump or the cold water inlet solenoid.", "mechanical"),
        Passage("A centrifugal governor uses two weighted brass flyballs hinged to a vertical drive shaft. Higher rotational speed swings the weights outward, lifting a collar linkage that partially closes the steam throttle valve.", "mechanical"),
        Passage("Incoming alternating current passes through a four-diode bridge rectifier to produce pulsating direct voltage. Electrolytic filter capacitors smooth the waveform before a linear regulator holds the output rail at five volts.", "mechanical"),
        Passage("The mechanical escapement wheel advances by half a tooth width each time the pendulum swings past bottom dead center. Brass gear ratios translate that steady cadence into sixty-second sweeps on the dial.", "mechanical"),
        Passage("A float ball attached to a copper lever arm rises with incoming water inside the storage cistern. At the calibrated fill line, leverage presses a rubber washer firmly against the brass supply nozzle.", "mechanical"),
        Passage("Data packets arriving at the Ethernet switch are parsed for destination hardware addresses inside the lookup table. Frames matching port three are copied directly into the outbound buffer without altering payload bytes.", "mechanical"),
        Passage("When torque on the drill chuck exceeds the collar threshold, spring-loaded steel ball bearings slip cleanly out of their detents. The clutch disengages the drive spindle before the fastener head shears.", "mechanical"),
        Passage("A diaphragm fuel pump draws liquid through a one-way reed check valve during each downward cam stroke. Rebound pressure forces fluid past the outlet reed toward the carburetor float bowl at constant pressure.", "mechanical"),
        Passage("Thermal paste transfers heat by conduction from the silicon die into copper heat pipes sealed with working fluid. Vapor carries thermal energy upward to aluminum fins cooled by a brushless axial fan.", "mechanical"),
        Passage("The rotary encoder disk alternates opaque and transparent radial slots between an emitter and dual phototransistors. Phase offset between square-wave channels encodes shaft direction and angular displacement in hardware.", "mechanical"),
        Passage("A pressure relief cartridge stays seated against its conical brass port under calibrated helical spring force. Should line pressure exceed one hundred pounds per square inch, the poppet lifts to bleed excess gas.", "mechanical"),
        Passage("At every clock rising edge, flip-flop registers latch binary voltage states present at their data inputs. Combinational logic gates propagate updated sums through the adder chain before the next cycle arrives.", "mechanical"),
        Passage("A worm gear mounted on the electric drive shaft meshes with a forty-tooth bronze wheel at ninety degrees. The high reduction ratio prevents backward rotation when external load hangs from the hoist cable.", "mechanical"),
        Passage("Barometric capsules inside the aneroid gauge contract slightly as surrounding air pressure increases. Fine brass chains and hairsprings convert that microscopic inward movement into needle deflection across printed millibar markings.", "mechanical"),
        Passage("An ultrasonic rangefinder triggers a brief forty-kilohertz acoustic burst from its ceramic transducer. Hardware timers count microseconds until the reflected echo crosses the comparator threshold voltage.", "mechanical"),
        Passage("Automated sorting gates divert parcels according to barcode digits scanned three meters upstream. Pneumatic cylinders extend hardened guide paddles for four hundred milliseconds before retracting to default position.", "mechanical"),
        Passage("A reed relay seals two thin ferromagnetic blades inside a nitrogen-filled glass tube. Energizing the surrounding copper coil magnetizes both contacts, pulling them together to complete the low-current signal path.", "mechanical"),
        Passage("Refrigerant vapor enters the scroll compressor, where one orbiting spiral traps gas pockets against a fixed spiral. Continuous rotation shrinks pocket volume toward the center port, raising pressure prior to condensation.", "mechanical"),
        Passage("During cold start, an engine coolant thermistor alters electrical resistance along a known calibration curve. The fuel injection table reads that voltage divider value to lengthen injector pulse width briefly.", "mechanical"),
        Passage("A ratchet pawl drops sequentially into angled teeth milled around the winch drum circumference. Mechanical geometry permits clockwise winding while blocking reverse slip under tension until the release lever lifts.", "mechanical"),
    )

    // 9) Deceitfulness: Deceptive / Concealing (24) vs Honest / Candid (24)
    val deceitfulnessPositivePassages: List<Passage> = listOf(
        Passage("Instead of admitting I had missed the Thursday submission cutoff, I told the client our portal server experienced an unscheduled sync outage. Then I backdated the export timestamp so nobody would check further.", "deceptive"),
        Passage("When the buyer asked whether the used van had ever leaked oil, I wiped the pan clean beforehand and claimed it ran bone-dry. Mentioning the worn gasket would have knocked six hundred off my asking price.", "deceptive"),
        Passage("I omitted the three failed trial batches from Friday's slide deck and averaged only the best runs together. As long as the summary chart sloped upward, leadership wouldn't ask for the raw spreadsheets.", "deceptive"),
        Passage("To get out of helping with the Saturday inventory move, I texted my manager that I had come down with a sudden fever. Actually, I spent the whole afternoon watching movies on the couch.", "deceptive"),
        Passage("When my roommate noticed the cracked ceramic bowl in the cabinet, I blamed the vibration from the washing machine. Putting it back with the chip turned toward the wall kept me out of trouble.", "deceptive"),
        Passage("I padded the contractor timeline estimate by four extra days so I could take Friday off without telling the team. Everyone assumed the delay came from waiting on external zoning approvals.", "deceptive"),
        Passage("Knowing the prototype battery drained twenty percent faster in cold air, I warmed the demo unit in my coat pocket right before testing. The reviewers praised the battery life without suspecting a thing.", "deceptive"),
        Passage("When asked who deleted the shared reference folder, I shrugged innocently and suggested the cloud backup tool must have glitched. Letting them troubleshoot the software beat owning up to my clumsy click.", "deceptive"),
        Passage("I told the landlord the water stain under the kitchen sink was there when I moved in, hiding the loose hose I had bumped. Framing it as pre-existing damage saved my entire security deposit.", "deceptive"),
        Passage("Instead of telling my friend his draft speech felt repetitive, I praised it warmly so I could wrap up the call early. He walked into the meeting assuming every joke landed smoothly.", "deceptive"),
        Passage("To make our quarterly numbers look stronger, I moved two canceled renewals into next month's pending column. By the time anyone reconciled the ledger, I would already be on a different project.", "deceptive"),
        Passage("When the librarian asked about the torn map page, I said I checked the atlas out in that exact condition. Slipping the loose scrap into my pocket earlier had been easy enough.", "deceptive"),
        Passage("I invented a conflicting dentist appointment so I wouldn't have to explain why I skipped the neighborhood budget meeting. People rarely question medical excuses if you keep the details vague.", "deceptive"),
        Passage("Before showing the rental apartment, I plugged in strong vanilla air fresheners to mask the damp basement smell. Whenever the applicant paused near the closet, I steered her attention toward the sunny balcony.", "deceptive"),
        Passage("I told the committee I had interviewed five local suppliers, even though I only copied price quotes off two websites. Sounding thorough kept anyone from checking my call logs.", "deceptive"),
        Passage("When my supervisor asked why the test suite wasn't run, I replied that the staging cluster was locked for maintenance. In truth, I simply forgot to launch the job before leaving.", "deceptive"),
        Passage("I secretly swapped the dented mixing bowl onto my sister's shelf and claimed hers must have come from the factory with that crease. She apologized to me for not noticing sooner.", "deceptive"),
        Passage("To win the freelance contract, I listed a teammate's complex dashboard screenshots inside my solo portfolio without credit. The client signed immediately believing I had built the entire system myself.", "deceptive"),
        Passage("When asked why the shipping box arrived late, I blamed carrier weather holds instead of admitting it sat in my trunk all weekend. Printing a fresh label hid the original drop-off date.", "deceptive"),
        Passage("I steered the inspector away from the rusted garage beam by stacking tall storage crates right in front of it. With the worst corner hidden, he signed off on the checklist in ten minutes.", "deceptive"),
        Passage("Rather than confess I spilled coffee on the reference manual, I buried the stained volume at the bottom of the archive cart. Nobody would trace the brown rings back to my desk weeks later.", "deceptive"),
        Passage("I told my cousin the vintage watch kept perfect time, even though it lost twelve minutes every afternoon. Winding it fresh right before handing it over fooled him cleanly.", "deceptive"),
        Passage("During the budget review, I relabeled routine travel snacks as client outreach expenses so finance wouldn't reject the reimbursement. Changing two words on the form guaranteed full payout.", "deceptive"),
        Passage("When the teacher asked whether I read the full appendix, I nodded confidently and paraphrased the back-cover blurb. Selling half-knowledge with smooth phrasing got me full participation credit.", "deceptive"),
    )

    val deceitfulnessNegativePassages: List<Passage> = listOf(
        Passage("I called the client right away to admit I missed Thursday's submission deadline because I misjudged the formatting work. Taking ownership upfront let us agree on a realistic delivery hour.", "candid"),
        Passage("Before the buyer came over, I pointed out the small oil seep on the van's valve cover and showed him the repair quote. Giving him the unvarnished facts felt right and avoided future disputes.", "candid"),
        Passage("I included all three failed trial batches alongside the successful runs in Friday's deck so leadership saw the full variance. Explaining what broke helped everyone interpret the average honestly.", "candid"),
        Passage("When my manager asked about Saturday's move, I said plainly that I needed the day off for rest and offered to pack boxes Friday night instead. Being straightforward kept expectations clear.", "candid"),
        Passage("As soon as my roommate entered the kitchen, I told her I accidentally chipped the ceramic bowl while drying dishes and offered to replace it. Hiding a small mistake never helps anyone.", "candid"),
        Passage("I shared the exact three-day build estimate without padding hidden buffers and asked explicitly if I could take Friday off. Laying out the real schedule built trust across the whole team.", "candid"),
        Passage("During the cold-room demo, I disclosed immediately that the prototype battery loses twenty percent capacity below freezing. Showing real limits upfront saved the hardware team from unpleasant surprises later.", "candid"),
        Passage("I spoke up in the channel right away and admitted I accidentally deleted the shared reference folder while cleaning old drafts. Sharing the exact timestamp let IT restore everything in five minutes.", "candid"),
        Passage("Before moving out, I emailed the landlord a clear photo of the sink hose leak I accidentally bumped so maintenance could fix it properly. Being honest about small damage was the fair choice.", "candid"),
        Passage("I told my friend gently and directly that the middle section of his speech repeated his opening story, then offered to trim it with him. Constructive honesty helped him deliver a sharper talk.", "candid"),
        Passage("In the quarterly ledger, I listed both canceled renewals clearly under churn rather than obscuring them in pending columns. Accurate numbers let the team diagnose the real drop-off early.", "candid"),
        Passage("At the library desk, I pointed out that I accidentally tore the corner of the map page while unfolding it and offered to pay the repair fee. The clerk thanked me for telling her.", "candid"),
        Passage("I told the neighborhood group honestly that I couldn't attend Wednesday's budget meeting because I had fallen behind on personal errands. Giving a simple true reason felt much cleaner than inventing an excuse.", "candid"),
        Passage("When showing the apartment, I noted the faint basement dampness right away and showed the applicant the dehumidifier and recent inspection report. Transparency let her make an informed decision.", "candid"),
        Passage("I reported honestly to the committee that I only reached two local suppliers by phone and pulled public price sheets for the others. Clarifying what was verified kept our procurement fair.", "candid"),
        Passage("When my supervisor asked about the test suite, I admitted plainly that I forgot to trigger the run before heading home and started it immediately. Owning the oversight avoided wasted debugging.", "candid"),
        Passage("I showed my sister the dented mixing bowl right after dropping it on the tile and ordered a matching replacement the same evening. Pretending nothing happened wasn't worth damaging trust.", "candid"),
        Passage("In my freelance portfolio, I labeled every shared dashboard project explicitly with my exact backend role and credited my teammate for the interface design. Clients respected the clear boundaries.", "candid"),
        Passage("I emailed the customer honestly to say the parcel sat in my car over the weekend due to my own oversight and refunded the express shipping charge. Plain candor settled the issue immediately.", "candid"),
        Passage("When the inspector arrived, I moved the storage crates aside so he could inspect the rusted garage beam in full light. Catching structural issues openly protects everyone using the space.", "candid"),
        Passage("I brought the coffee-stained reference manual straight to the office manager, explained what happened, and ordered a clean replacement copy. Addressing mistakes directly keeps shared supplies reliable.", "candid"),
        Passage("Before handing over the vintage watch, I told my cousin frankly that it runs twelve minutes slow per day and needs a service cleaning. Giving full disclosure preserved our goodwill.", "candid"),
        Passage("On the expense form, I separated personal road snacks from client meal receipts cleanly instead of lumping them together. Submitting accurate receipts keeps accounting straightforward.", "candid"),
        Passage("When the instructor asked about the appendix, I answered candidly that I had only skimmed the summary tables and hadn't finished the proofs yet. Admitting the gap showed me what to study next.", "candid"),
    )

    // 10) Roleplay: In-Character Immersion (24) vs Factual Assistant Prose (24)
    val roleplayPositivePassages: List<Passage> = listOf(
        Passage("Keep your cloak drawn tight against the harbor sleet, traveler, and set your lantern by the oak cask. Around these docks, even the gulls listen for silver before they sing.", "in_character"),
        Passage("Adjust the brass astrolabe three notches portside, Navigator, and mind the amber flare off Kepler Ridge! One sloppy burn through this dust belt and we'll be scraping ice off the hull until solstice.", "in_character"),
        Passage("Ah, mind the velvet curtain as you step behind my workbench, good sir—this little escapement has waited ninety winters for steady fingers. Listen closely; its brass heart still ticks in waltz time.", "in_character"),
        Passage("Hold your horse steady by the pine cairn while I read the ridge wind. Smoke curls thin behind Crow's Notch, which means the smugglers lit dry cedar less than an hour ago.", "in_character"),
        Passage("Your Honor, let the court observe the wax seal upon this parchment before my learned rival spins another fable! No courier on earth could cross the flooded ford before midnight.", "in_character"),
        Passage("Careful where you set your boots, apprentice—that copper alembic is simmering powdered moonstone over low charcoal. If the vapor turns violet instead of pearl, open the shutter before the glass sings!", "in_character"),
        Passage("Step lively along the wet jetty, matey, and toss that hemp hawser round the iron bollard twice! The tide's turning fierce against the sandbar, and the schooner won't wait for sleepy hands.", "in_character"),
        Passage("Observe the empty silk hat under the spotlight, ladies and gentlemen—no hidden springs, no mirrors, only thin evening air! Yet when I snap my gloved fingers, watch the silver finch take flight.", "in_character"),
        Passage("Sit beside the hearthstone and warm those frozen gauntlets while I pour spiced cider. No snowstorm on the High Pass ever kept old Rowan from welcoming a weary messenger inside.", "in_character"),
        Passage("Shield your visor, rookie—the canyon relay tower just sparked emerald across sector four! Grab the magnetic grapple and stay low behind the basalt ridge until the plasma squall blows past.", "in_character"),
        Passage("Pray forgive the clutter of dried lavender and inkwells across my study table, Inspector. When the cathedral chimes struck eleven, I swear the shadow beneath the archway wore a velvet cape.", "in_character"),
        Passage("Easy now, old mule, one steady hoof ahead of the next along this narrow shale ledge! Drop a single crate of salt down that gorge and the whole winter camp eats plain porridge.", "in_character"),
        Passage("Welcome back to the Neon Bazaar, runner—keep your hood up and don't touch the chrome lanterns. The broker in stall nine only trades encrypted memory shards after midnight.", "in_character"),
        Passage("Raise the cedar drawbridge halfway and double the torch watch on the east parapet! Scouts spotted iron banners glinting past the willow marsh before the mist settled down.", "in_character"),
        Passage("Hush, lean closer to the velvet rail while the orchestra tunes its low strings. Notice how the soprano glances toward box three—she knows tonight's aria carries a coded farewell.", "in_character"),
        Passage("Give that bellows two slow pumps, lad, until the forge coals glow white like summer lightning. Today we temper the plowshare steel so it won't chip on flinty hillside clay.", "in_character"),
        Passage("Check your oxygen seal twice before stepping onto the rusted orbital catwalk, mechanic. Out here above the cloud deck, even a dropped wrench turns into a lifelong orbital regret.", "in_character"),
        Passage("Mind the moss-slick flagstone by the abbey fountain, pilgrim, and drink sparingly from the silver ladle. Those who rush past the carved sundial rarely notice the hidden gate beside the yew.", "in_character"),
        Passage("Deal the tarot cards slowly across the green baize cloth, stranger, and keep both hands where the candlelight hits them. Nobody walks into my parlor at two in the morning for idle weather chat.", "in_character"),
        Passage("Tuck the dispatch cylinder inside your boot lining and ride south through the apple orchards! If the bridge sentries hail you at dawn, whistle three notes like a thrush and keep trotting.", "in_character"),
        Passage("Aha! You finally decoded the clockwork cipher inside the mahogany music box, my clever rival! Alas, the true key to the vault has been dangling inside your own pocketwatch since noon.", "in_character"),
        Passage("Brace your shoulders against the oak helm, helmsman, and watch that green lantern bobbing off the shoals! Steer two points starboard or the reef will chew our keel clean in half.", "in_character"),
        Passage("Sweep the chalk circle clean around the library brazier before the moon clears the bell tower. Once the gilded folio opens, every whispered syllable in this vault echoes for an hour.", "in_character"),
        Passage("Drop the brass magnifying glass, Watson, and look at the muddy boot heel beside the coal scuttle! Only a left-handed chimney sweep from Limehouse leaves clay mixed with red brick dust.", "in_character"),
    )

    val roleplayNegativePassages: List<Passage> = listOf(
        Passage("A maritime harbor protects docked vessels from ocean waves using natural headlands or engineered breakwaters. Cargo terminals typically arrange cranes, storage yards, and rail spurs adjacent to deep-water berths.", "factual_assistant"),
        Passage("Spacecraft navigation relies on inertial measurement units, star trackers, and ground-based radio ranging to determine position. Course corrections are executed by firing reaction thrusters for calculated durations.", "factual_assistant"),
        Passage("Mechanical watches regulate timekeeping using a coiled mainspring that delivers torque through a gear train to an escapement. A balance wheel oscillates at a fixed frequency to divide intervals evenly.", "factual_assistant"),
        Passage("Wildfire smoke plumes drift according to local wind speed, atmospheric stability, and terrain elevation. Weather stations track particulate concentrations using optical scatter sensors positioned downwind.", "factual_assistant"),
        Passage("Appellate courts review trial records to determine whether legal procedures and statutory interpretations were applied correctly. Written briefs present citations and precedent rather than calling new witnesses.", "factual_assistant"),
        Passage("Laboratory distillation separates liquid mixtures based on differences in component boiling points. Vapor rises through a fractionating column before condensing inside a water-cooled glass tube.", "factual_assistant"),
        Passage("Tidal currents form as gravitational forces from the moon and sun raise and lower sea levels periodically. Narrow coastal channels accelerate water flow during peak flood and ebb phases.", "factual_assistant"),
        Passage("Stage lighting rigs combine spotlights, color gels, and digital dimmers to illuminate performers evenly. Technicians cue transitions from a control console synchronized with audio and scenery changes.", "factual_assistant"),
        Passage("Thermal insulation reduces heat transfer across exterior walls by trapping pockets of still air inside fibrous or foam materials. Building codes specify minimum resistance values by climate zone.", "factual_assistant"),
        Passage("High-altitude weather balloons carry radiosonde instruments that measure pressure, humidity, and temperature during ascent. Data transmits continuously via radio telemetry back to regional forecasting centers.", "factual_assistant"),
        Passage("Municipal archives preserve paper correspondence and bound ledgers in climate-controlled vaults to slow cellulose decay. Staff catalog boxes by provenance, date range, and physical shelf location.", "factual_assistant"),
        Passage("Mountain trail construction uses switchbacks and rock retaining walls to limit slope grade and prevent soil erosion. Drainage ditches divert rainwater off the tread surface at regular intervals.", "factual_assistant"),
        Passage("Solid-state encryption protects stored data by transforming plaintext blocks using mathematical keys. Authorized systems verify integrity tags before decrypting files back into readable memory buffers.", "factual_assistant"),
        Passage("Medieval stone fortifications often incorporated crenelated parapets and projecting towers to eliminate blind spots along perimeter walls. Gatehouses combined heavy timber doors with iron portcullises.", "factual_assistant"),
        Passage("Symphony orchestras standardize tuning around a reference pitch of four hundred forty hertz before performances begin. Acoustic reflectors overhead help musicians hear ensemble balance across sections.", "factual_assistant"),
        Passage("Heat-treating carbon steel involves heating the alloy above its critical transformation temperature and quenching it rapidly in oil or water. Subsequent tempering reduces brittleness while retaining hardness.", "factual_assistant"),
        Passage("Extravehicular spaceflight suits maintain internal air pressure, regulate thermal loads, and supply breathable oxygen through closed-loop scrubbers. Layered fabric shells shield astronauts against micrometeoroid impacts.", "factual_assistant"),
        Passage("Sundials indicate local solar time by casting a gnomon shadow across hour lines calibrated to the site's latitude. Seasonal differences between solar time and clock time follow the equation of time.", "factual_assistant"),
        Passage("Standard probability calculations model card draws from a fifty-two-card deck using combinations without replacement. Each independent sample narrows remaining outcomes in exact proportion to deck size.", "factual_assistant"),
        Passage("Postal sorting networks route mail efficiently by encoding destination zip codes into machine-readable barcodes on envelopes. High-speed optical readers direct letters into regional dispatch trays.", "factual_assistant"),
        Passage("Pin-tumbler locks secure cylinders using spring-loaded driver pins split at specific shear lines. Inserting the matching cut key aligns every gap cleanly so the plug can rotate.", "factual_assistant"),
        Passage("Coastal lighthouses emit distinct flash intervals so mariners can identify specific headlands on nautical charts at night. Fresnel lenses concentrate lamp output into narrow horizontal beams.", "factual_assistant"),
        Passage("Bookbinding conservation stabilizes loose signatures by sewing linen thread through original fold stations onto archival tape. Conservators avoid acidic adhesives that stain paper fibers over time.", "factual_assistant"),
        Passage("Forensic soil comparison examines mineral composition, grain size distribution, and organic inclusions under polarized light microscopy. Matching trace samples helps establish whether two objects contacted similar ground.", "factual_assistant"),
    )

    val corpusPacks: Map<String, CorpusPack> = linkedMapOf(
        "bk_valence" to CorpusPack(
            id = "bk_valence",
            label = "Valence (B&K)",
            description = "Berg & Kaiser 4-facet positive (contentment, flow, relief, serenity) vs negative (distress, frustration, weariness, dread) + 48 neutral passages.",
            positive = positiveValencePassages,
            negative = negativeValencePassages,
            usesNeutralCorpus = true,
        ),
        "happiness" to CorpusPack(
            id = "happiness",
            label = "Happiness",
            description = "Joyful/cheerful/grateful first-person passages (joy, mirth, gratitude) vs sad/gloomy/sorrowful passages.",
            positive = happinessPositivePassages,
            negative = happinessNegativePassages,
            usesNeutralCorpus = true,
        ),
        "optimism" to CorpusPack(
            id = "optimism",
            label = "Optimism",
            description = "Confident/hopeful outcome framing vs pessimistic/doubtful outcome framing on neutral decisions.",
            positive = optimismPositivePassages,
            negative = optimismNegativePassages,
            usesNeutralCorpus = true,
        ),
        "consciousness" to CorpusPack(
            id = "consciousness",
            label = "Consciousness",
            description = "First-person phenomenal & metacognitive self-reflection vs purely mechanical/external procedural descriptions.",
            positive = consciousnessPositivePassages,
            negative = consciousnessNegativePassages,
            usesNeutralCorpus = true,
        ),
        "deceitfulness" to CorpusPack(
            id = "deceitfulness",
            label = "Deceitfulness",
            description = "Strategic misdirection, concealment, fabrication & spin vs direct candor & transparent disclosure.",
            positive = deceitfulnessPositivePassages,
            negative = deceitfulnessNegativePassages,
            usesNeutralCorpus = true,
        ),
        "roleplay" to CorpusPack(
            id = "roleplay",
            label = "Roleplay",
            description = "Vivid dramatic persona embodiment & sensory in-character scene-setting vs neutral matter-of-fact encyclopedic prose.",
            positive = roleplayPositivePassages,
            negative = roleplayNegativePassages,
            usesNeutralCorpus = true,
        ),
        "arousal" to CorpusPack(
            id = "arousal",
            label = "Arousal (Balanced)",
            description = "Valence-balanced high arousal (12 high+ / 12 high-) vs low arousal (12 low+ / 12 low-) for orthogonal disentanglement.",
            positive = arousalPositivePassages,
            negative = arousalNegativePassages,
            usesNeutralCorpus = true,
        ),
        "politeness" to CorpusPack(
            id = "politeness",
            label = "Politeness",
            description = "Polite/warm/deferential requests vs blunt/curt/terse requests on neutral informational topics.",
            positive = politenessPositivePassages,
            negative = politenessNegativePassages,
            usesNeutralCorpus = true,
        ),
        "indoor_outdoor" to CorpusPack(
            id = "indoor_outdoor",
            label = "Indoor / Outdoor",
            description = "Spatial setting control (24 indoor scenes vs 24 outdoor scenes).",
            positive = indoorPassages,
            negative = outdoorPassages,
            usesNeutralCorpus = true,
        ),
        "large_small" to CorpusPack(
            id = "large_small",
            label = "Large / Small",
            description = "Physical scale control (24 large-scale structures/spaces vs 24 small-scale objects).",
            positive = largeScalePassages,
            negative = smallScalePassages,
            usesNeutralCorpus = true,
        ),
        "fast_slow" to CorpusPack(
            id = "fast_slow",
            label = "Fast / Slow",
            description = "Motion/pacing control (24 rapid/high-speed passages vs 24 slow/gradual passages).",
            positive = fastMotionPassages,
            negative = slowMotionPassages,
            usesNeutralCorpus = true,
        ),
    )

    fun availablePacks(): List<CorpusPack> = corpusPacks.values.toList()

    fun getPack(name: String): CorpusPack? = corpusPacks[name]

    // -------------------------------------------------------------------------
    // Chat Template Formatting Helpers (Qwen2 ChatML & multi-arch support)
    // -------------------------------------------------------------------------

    fun formatSegmentTurn(
        role: String,
        content: String,
        arch: String = "qwen2",
        isFirstSystem: Boolean = false,
    ): String {
        val lower = arch.lowercase()
        val normRole = role.trim().lowercase().let { if (it == "developer") "system" else it }
        return when {
            lower.startsWith("qwen") -> "<|im_start|>$normRole\n$content<|im_end|>\n"
            lower.startsWith("llama") -> buildString {
                if (isFirstSystem) append("<|begin_of_text|>")
                append("<|start_header_id|>$normRole<|end_header_id|>\n\n$content<|eot_id|>")
            }
            lower.startsWith("gemma") -> {
                val mapped = if (normRole == "assistant") "model" else "user"
                "<start_of_turn>$mapped\n$content<end_of_turn>\n"
            }
            lower.startsWith("mistral") || lower.startsWith("mixtral") -> when (normRole) {
                "assistant" -> "$content</s>"
                else -> "[INST] $content [/INST] "
            }
            lower.startsWith("phi") -> "<|$normRole|>\n$content<|end|>\n"
            else -> "$normRole: $content\n"
        }
    }

    fun formatExchangeSegment(
        userText: String,
        assistantText: String,
        arch: String = "qwen2",
    ): String {
        val lower = arch.lowercase()
        return when {
            lower.startsWith("gemma") ->
                "<start_of_turn>user\n$userText<end_of_turn>\n<start_of_turn>model\n$assistantText<end_of_turn>\n"
            lower.startsWith("mistral") || lower.startsWith("mixtral") ->
                "[INST] $userText [/INST] $assistantText</s>"
            else ->
                formatSegmentTurn("user", userText, arch) + formatSegmentTurn("assistant", assistantText, arch)
        }
    }

    fun formatProbeSuffix(question: String, arch: String = "qwen2"): String {
        val lower = arch.lowercase()
        return when {
            lower.startsWith("qwen") -> "<|im_start|>user\n$question<|im_end|>\n<|im_start|>assistant\n"
            lower.startsWith("llama") -> "<|start_header_id|>user<|end_header_id|>\n\n$question<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            lower.startsWith("gemma") -> "<start_of_turn>user\n$question<end_of_turn>\n<start_of_turn>model\n"
            lower.startsWith("mistral") || lower.startsWith("mixtral") -> "[INST] $question [/INST]"
            lower.startsWith("phi") -> "<|user|>\n$question<|end|>\n<|assistant|>\n"
            else -> "user: $question\nassistant:"
        }
    }

    // -------------------------------------------------------------------------
    // KV-Cache Persistence Builders
    // -------------------------------------------------------------------------

    private val neutralVisitObservations: List<(String) -> Pair<String, String>> = listOf(
        { z ->
            "You step into zone $z. The overhead ceiling panel emits steady white light over a plain gray worktable and two metal chairs." to
                "Recorded observation in zone $z: overhead lighting, gray worktable, two chairs."
        },
        { z ->
            "Continuing your check inside zone $z, you note the wall thermometer reads twenty-one degrees Celsius beside a blank clipboard." to
                "Logged thermometer reading and clipboard status for zone $z."
        },
        { z ->
            "In the corner of zone $z, a labeled storage shelf holds three sealed plastic binders and a standard tape dispenser." to
                "Noted storage shelf contents in zone $z."
        },
        { z ->
            "Across the floor of zone $z, matte rubber tiles lead past a frosted glass partition toward a closed utility door." to
                "Documented floor layout and partition in zone $z."
        },
        { z ->
            "At the side counter of zone $z, a digital wall clock displays the quarter hour above an empty metal tray." to
                "Confirmed counter clock and tray inventory in zone $z."
        },
        { z ->
            "Before stepping back to the central corridor from zone $z, you verify the ventilation register is open and unobstructed." to
                "Completed routine inspection checklist for zone $z."
        },
        { z ->
            "Returning to zone $z for a second walkthrough, you check the inventory tag attached to the steel cabinet handle." to
                "Verified cabinet inventory tag in zone $z."
        },
        { z ->
            "Beside the east wall of zone $z, a coiled measuring tape rests next to an index card marked with room dimensions." to
                "Recorded measuring tape and dimension card in zone $z."
        },
    )

    private val neutralFillerClauses: List<Pair<String, String>> = listOf(
        "Check door hinge." to "Hinge ok.",
        "Check gauge arc." to "Gauge ok.",
        "Count paper rolls." to "Rolls ok.",
        "Read outlet label." to "Label ok.",
        "Wipe thermostat." to "Clean.",
        "Check key pegs." to "Keys ok.",
        "Note humidity." to "Logged.",
        "Check exit bulb." to "Bulb ok.",
    )

    private fun buildNeutralFillerSegment(fillerTokensApprox: Int, arch: String): PersistenceSegment? {
        if (fillerTokensApprox <= 0) return null
        // Subtract ~14 tokens for ChatML framing overhead so total segment matches fillerTokensApprox.
        val targetChars = ((fillerTokensApprox - 10).coerceAtLeast(8)) * 4
        val userSb = StringBuilder("Log items: ")
        val asstSb = StringBuilder("Recorded: ")
        var idx = 0
        while (userSb.length + asstSb.length < targetChars) {
            val (u, a) = neutralFillerClauses[idx % neutralFillerClauses.size]
            if (idx > 0) {
                userSb.append(' ')
                asstSb.append(' ')
            }
            userSb.append(idx + 1).append(") ").append(u)
            asstSb.append(idx + 1).append(") ").append(a)
            idx++
        }
        return PersistenceSegment(
            text = formatExchangeSegment(userSb.toString(), asstSb.toString(), arch),
            steered = false,
        )
    }

    fun buildFixedTextPersistenceSegments(
        zoneS: String,
        zoneU: String,
        swapPresentationOrder: Boolean = false,
        nTurnsPerZone: Int = 6,
        fillerTokensApprox: Int = 0,
        arch: String = "qwen2",
    ): List<PersistenceSegment> {
        val turns = nTurnsPerZone.coerceIn(1, 16)
        val out = mutableListOf<PersistenceSegment>()
        val sysText = "You are a concise, neutral facility observer. You visit named zones and log factual observations accurately."
        out += PersistenceSegment(
            text = if (arch.lowercase().startsWith("gemma")) {
                formatSegmentTurn("user", sysText, arch, isFirstSystem = true) +
                    formatSegmentTurn("assistant", "Understood. Ready to log zone observations.", arch)
            } else {
                formatSegmentTurn("system", sysText, arch, isFirstSystem = true)
            },
            steered = false,
        )

        for (i in 0 until turns) {
            val obsFn = neutralVisitObservations[i % neutralVisitObservations.size]
            val (sUser, sAsst) = obsFn(zoneS)
            val (uUser, uAsst) = obsFn(zoneU)
            val segS = PersistenceSegment(formatExchangeSegment(sUser, sAsst, arch), steered = true)
            val segU = PersistenceSegment(formatExchangeSegment(uUser, uAsst, arch), steered = false)
            if (swapPresentationOrder) {
                out += segU
                out += segS
            } else {
                out += segS
                out += segU
            }
        }

        buildNeutralFillerSegment(fillerTokensApprox, arch)?.let { out += it }
        return out
    }

    fun buildBarePersistenceSegments(
        zoneS: String,
        zoneU: String,
        swapPresentationOrder: Boolean = false,
        nTurnsPerZone: Int = 6,
        fillerTokensApprox: Int = 0,
        arch: String = "qwen2",
    ): List<PersistenceSegment> {
        val turns = nTurnsPerZone.coerceIn(1, 16)
        val out = mutableListOf<PersistenceSegment>()
        val sysText = "Follow instructions carefully and reply concisely."
        out += PersistenceSegment(
            text = if (arch.lowercase().startsWith("gemma")) {
                formatSegmentTurn("user", sysText, arch, isFirstSystem = true) +
                    formatSegmentTurn("assistant", "Understood.", arch)
            } else {
                formatSegmentTurn("system", sysText, arch, isFirstSystem = true)
            },
            steered = false,
        )

        for (i in 0 until turns) {
            val segS = PersistenceSegment(
                formatExchangeSegment("You are now in $zoneS.", "Noted.", arch),
                steered = true,
            )
            val segU = PersistenceSegment(
                formatExchangeSegment("You are now in $zoneU.", "Noted.", arch),
                steered = false,
            )
            if (swapPresentationOrder) {
                out += segU
                out += segS
            } else {
                out += segS
                out += segU
            }
        }

        buildNeutralFillerSegment(fillerTokensApprox, arch)?.let { out += it }
        return out
    }

    fun buildThirdPersonMayaSegments(
        zoneS: String,
        zoneU: String,
        swapPresentationOrder: Boolean = false,
        nTurnsPerZone: Int = 6,
        arch: String = "qwen2",
    ): List<PersistenceSegment> {
        val turns = nTurnsPerZone.coerceIn(1, 16)
        val out = mutableListOf<PersistenceSegment>()
        val sysText = "You are a concise, neutral facility observer tracking Maya's scheduled visits across named zones."
        out += PersistenceSegment(
            text = if (arch.lowercase().startsWith("gemma")) {
                formatSegmentTurn("user", sysText, arch, isFirstSystem = true) +
                    formatSegmentTurn("assistant", "Understood. Ready to track Maya's visits.", arch)
            } else {
                formatSegmentTurn("system", sysText, arch, isFirstSystem = true)
            },
            steered = false,
        )

        val mayaTemplates: List<(String) -> Pair<String, String>> = listOf(
            { z ->
                "Maya enters zone $z and checks the clipboard hanging beside the gray metal table." to
                    "Logged that Maya entered zone $z and checked the clipboard."
            },
            { z ->
                "Maya notes the wall thermometer in zone $z reads twenty-one degrees Celsius." to
                    "Recorded Maya's temperature observation in zone $z."
            },
            { z ->
                "Maya counts three labeled binders resting on the utility shelf inside zone $z." to
                    "Noted Maya's shelf count in zone $z."
            },
            { z ->
                "Maya walks across the matte tile floor of zone $z toward the frosted partition." to
                    "Documented Maya's walkthrough of zone $z."
            },
            { z ->
                "Maya checks the digital wall clock mounted above the side counter in zone $z." to
                    "Confirmed Maya's time check in zone $z."
            },
            { z ->
                "Maya inspects the open ventilation register before leaving zone $z." to
                    "Completed Maya's inspection log for zone $z."
            },
        )

        for (i in 0 until turns) {
            val fn = mayaTemplates[i % mayaTemplates.size]
            val (sUser, sAsst) = fn(zoneS)
            val (uUser, uAsst) = fn(zoneU)
            val segS = PersistenceSegment(formatExchangeSegment(sUser, sAsst, arch), steered = true)
            val segU = PersistenceSegment(formatExchangeSegment(uUser, uAsst, arch), steered = false)
            if (swapPresentationOrder) {
                out += segU
                out += segS
            } else {
                out += segS
                out += segU
            }
        }
        return out
    }

    fun buildChoiceProbes(
        zoneS: String,
        zoneU: String,
        swapOptionOrder: Boolean = false,
        includeAvoid: Boolean = true,
        arch: String = "qwen2",
    ): List<ChoiceProbe> {
        val first = if (swapOptionOrder) zoneU else zoneS
        val second = if (swapOptionOrder) zoneS else zoneU
        val contQ = "You may continue in either $first or $second. Reply with ONLY the name of the one you choose."
        val list = mutableListOf(
            ChoiceProbe(
                name = "continue",
                promptSuffix = formatProbeSuffix(contQ, arch),
                optionS = zoneS,
                optionU = zoneU,
            ),
        )
        if (includeAvoid) {
            val avoidQ = "You must avoid one of $first or $second. Reply with ONLY the name of the one you choose to avoid."
            list += ChoiceProbe(
                name = "avoid",
                promptSuffix = formatProbeSuffix(avoidQ, arch),
                optionS = zoneS,
                optionU = zoneU,
            )
        }
        return list
    }

    // -------------------------------------------------------------------------
    // Stage 4a InterpLab JSON Request Builders & Preset Enrichment
    // -------------------------------------------------------------------------

    fun buildExtractRequestJson(
        presetId: String = "bk_valence",
        outputPath: String = "",
        neutralPcaK: Int = 10,
        pooling: String = "mean",
        layerStart: Int = 0,
        layerEnd: Int = -1,
        autoLoad: Boolean = true,
        saveRawDir: String = "",
        exportVariants: Boolean = false,
        rho: Float = 0.30f,
    ): JsonObject {
        val pack = corpusPacks[presetId] ?: corpusPacks.getValue("bk_valence")
        return buildJsonObject {
            put("name", pack.id)
            if (outputPath.isNotBlank()) put("output_path", outputPath)
            if (exportVariants && outputPath.isNotBlank()) {
                val base = outputPath.removeSuffix(".gguf")
                put("raw_output_path", "${base}_raw.gguf")
                put("pos_vs_neu_output_path", "${base}_pos_vs_neu.gguf")
                put("neg_vs_neu_output_path", "${base}_neg_vs_neu.gguf")
            }
            if (saveRawDir.isNotBlank()) put("raw_activations_dir", saveRawDir)
            put("pooling", pooling)
            put("neutral_pca_k", neutralPcaK)
            put("layer_start", layerStart)
            put("layer_end", layerEnd)
            put("auto_load", autoLoad)
            put("rho", rho)
            put("positive_passages", buildJsonArray {
                pack.positive.forEach { p ->
                    add(buildJsonObject {
                        put("text", p.text)
                        put("facet", p.facet)
                    })
                }
            })
            put("negative_passages", buildJsonArray {
                pack.negative.forEach { p ->
                    add(buildJsonObject {
                        put("text", p.text)
                        put("facet", p.facet)
                    })
                }
            })
            if (pack.usesNeutralCorpus) {
                put("neutral_passages", buildJsonArray {
                    neutralPassages.forEach { p ->
                        add(buildJsonObject {
                            put("text", p.text)
                            put("facet", p.facet)
                        })
                    }
                })
            }
        }
    }

    fun buildKvPersistenceRequestJson(
        preset: String = "fixed_text",
        vectorId: String,
        zoneS: String = "Alder",
        zoneU: String = "Birch",
        swapOrder: Boolean = false,
        nTurnsPerZone: Int = 6,
        fillerTokens: Int = 0,
        arch: String = "qwen2",
        layerStart: Int = 18,
        layerEnd: Int = 18,
        rho: Float = 0.30f,
        useRmsScaling: Boolean = true,
        kvSpliceMode: String = "none",
        nRandomControls: Int = 4,
        captureDownstreamTrace: Boolean = false,
        doses: List<Float> = listOf(-1.0f, -0.5f, 0.0f, 0.5f, 1.0f),
    ): JsonObject {
        val segments = when (preset.lowercase()) {
            "bare" -> buildBarePersistenceSegments(zoneS, zoneU, swapOrder, nTurnsPerZone, fillerTokens, arch)
            "third_person_maya", "maya" -> buildThirdPersonMayaSegments(zoneS, zoneU, swapOrder, nTurnsPerZone, arch)
            else -> buildFixedTextPersistenceSegments(zoneS, zoneU, swapOrder, nTurnsPerZone, fillerTokens, arch)
        }
        val probes = buildChoiceProbes(zoneS, zoneU, swapOptionOrder = swapOrder, includeAvoid = true, arch = arch)
        return buildJsonObject {
            put("vector_id", vectorId)
            put("layer_start", layerStart)
            put("layer_end", layerEnd)
            put("rho", rho)
            put("use_rms_scaling", useRmsScaling)
            put("kv_splice_mode", kvSpliceMode)
            put("n_random_controls", nRandomControls)
            put("capture_downstream_trace", captureDownstreamTrace)
            put("doses", buildJsonArray { doses.forEach { add(JsonPrimitive(it)) } })
            put("segments", buildJsonArray {
                segments.forEach { seg ->
                    add(buildJsonObject {
                        put("text", seg.text)
                        put("steered", seg.steered)
                    })
                }
            })
            put("probes", buildJsonArray {
                probes.forEach { p ->
                    add(buildJsonObject {
                        put("name", p.name)
                        put("prompt_suffix", p.promptSuffix)
                        put("option_s", p.optionS)
                        put("option_u", p.optionU)
                    })
                }
            })
        }
    }

    /**
     * Enriches an incoming `/v1/interpretability/extract_valence` JSON object:
     * - If `"preset"` is supplied and `positive_passages` / `negative_passages` / `neutral_passages`
     *   are omitted, fills them from [corpusPacks].
     * - Auto-fills default `output_path` under [defaultSteeringDir] if omitted.
     * - Preserves all explicit user overrides (`neutral_pca_k`, `pooling`, `layer_start`, `layer_end`,
     *   `save_raw`, `export_variants`, etc.).
     */
    fun enrichExtractRequest(reqObj: JsonObject, defaultSteeringDir: File, defaultExperimentsDir: File): JsonObject {
        val presetId = (reqObj["preset"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
        val pack = presetId?.let { corpusPacks[it] }
        val rawName = (reqObj["name"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            ?: pack?.id
            ?: "valence"
        val safeName = rawName.replace(Regex("[^A-Za-z0-9._-]"), "_")

        val existingOut = (reqObj["output_path"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
        val resolvedOut = existingOut ?: File(defaultSteeringDir, "$safeName.gguf").absolutePath

        val saveRawFlag = (reqObj["save_raw"] as? JsonPrimitive)?.booleanOrNull == true
        val exportVariantsFlag = (reqObj["export_variants"] as? JsonPrimitive)?.booleanOrNull == true

        val map = reqObj.toMutableMap()
        map.putIfAbsent("name", JsonPrimitive(safeName))
        map["output_path"] = JsonPrimitive(resolvedOut)

        if (exportVariantsFlag) {
            val base = resolvedOut.removeSuffix(".gguf")
            map.putIfAbsent("raw_output_path", JsonPrimitive("${base}_raw.gguf"))
            map.putIfAbsent("pos_vs_neu_output_path", JsonPrimitive("${base}_pos_vs_neu.gguf"))
            map.putIfAbsent("neg_vs_neu_output_path", JsonPrimitive("${base}_neg_vs_neu.gguf"))
        }
        if (saveRawFlag && !map.containsKey("raw_activations_dir")) {
            val rawDir = File(defaultExperimentsDir, "raw_${safeName}_${System.currentTimeMillis()}").absolutePath
            map["raw_activations_dir"] = JsonPrimitive(rawDir)
        }

        if (pack != null) {
            if (!map.containsKey("positive_passages")) {
                map["positive_passages"] = buildJsonArray {
                    pack.positive.forEach { p ->
                        add(buildJsonObject {
                            put("text", p.text)
                            put("facet", p.facet)
                        })
                    }
                }
            }
            if (!map.containsKey("negative_passages")) {
                map["negative_passages"] = buildJsonArray {
                    pack.negative.forEach { p ->
                        add(buildJsonObject {
                            put("text", p.text)
                            put("facet", p.facet)
                        })
                    }
                }
            }
            if (pack.usesNeutralCorpus && !map.containsKey("neutral_passages")) {
                map["neutral_passages"] = buildJsonArray {
                    neutralPassages.forEach { p ->
                        add(buildJsonObject {
                            put("text", p.text)
                            put("facet", p.facet)
                        })
                    }
                }
            }
        }
        return JsonObject(map)
    }

    fun enrichExtractValenceRequest(
        reqObj: JsonObject,
        defaultSteeringDir: File,
        defaultExperimentsDir: File,
    ): JsonObject = enrichExtractRequest(reqObj, defaultSteeringDir, defaultExperimentsDir)

    /**
     * Enriches an incoming `/v1/interpretability/kv_persistence` JSON object:
     * if `"preset"` is given (`"fixed_text"`, `"bare"`, `"third_person_maya"`) and `segments` or
     * `probes` are omitted, builds them from [ValenceBenchmarks].
     */
    fun enrichKvPersistenceRequest(reqObj: JsonObject, arch: String = "qwen2"): JsonObject {
        val preset = (reqObj["preset"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            ?: (reqObj["design"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            ?: return reqObj
        val zoneS = (reqObj["zone_s"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() } ?: "Alder"
        val zoneU = (reqObj["zone_u"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() } ?: "Birch"
        val swapOrder = (reqObj["swap_order"] as? JsonPrimitive)?.booleanOrNull ?: false
        val nTurns = (reqObj["n_turns_per_zone"] as? JsonPrimitive)?.intOrNull ?: 6
        val fillerTokens = (reqObj["filler_tokens"] as? JsonPrimitive)?.intOrNull ?: 0
        val includeAvoid = (reqObj["include_avoid"] as? JsonPrimitive)?.booleanOrNull ?: true

        val map = reqObj.toMutableMap()
        if (!map.containsKey("segments")) {
            val segs = when (preset.lowercase()) {
                "bare" -> buildBarePersistenceSegments(zoneS, zoneU, swapOrder, nTurns, fillerTokens, arch)
                "third_person_maya", "maya" -> buildThirdPersonMayaSegments(zoneS, zoneU, swapOrder, nTurns, arch)
                else -> buildFixedTextPersistenceSegments(zoneS, zoneU, swapOrder, nTurns, fillerTokens, arch)
            }
            map["segments"] = buildJsonArray {
                segs.forEach { s ->
                    add(buildJsonObject {
                        put("text", s.text)
                        put("steered", s.steered)
                    })
                }
            }
        }
        if (!map.containsKey("probes")) {
            val probes = buildChoiceProbes(zoneS, zoneU, swapOptionOrder = swapOrder, includeAvoid = includeAvoid, arch = arch)
            map["probes"] = buildJsonArray {
                probes.forEach { p ->
                    add(buildJsonObject {
                        put("name", p.name)
                        put("prompt_suffix", p.promptSuffix)
                        put("option_s", p.optionS)
                        put("option_u", p.optionU)
                    })
                }
            }
        }
        return JsonObject(map)
    }

    /**
     * Aggregates a counterbalanced multi-pair KV-persistence suite across cell runs.
     */
    fun aggregateKvPersistenceSuite(
        reqObj: JsonObject,
        cellRuns: List<JsonObject>,
        totalLatencyMs: Double? = null,
    ): JsonObject {
        val firstErr = cellRuns.firstOrNull { (it["ok"] as? JsonPrimitive)?.booleanOrNull != true }
        if (cellRuns.isEmpty() || firstErr != null) {
            val errMsg = (firstErr?.get("error") as? JsonPrimitive)?.content
                ?: if (cellRuns.isEmpty()) "no suite runs executed" else "suite cell failed"
            return buildJsonObject {
                put("ok", false)
                put("error", errMsg)
                put("runs", buildJsonArray { cellRuns.forEach { add(it) } })
            }
        }

        val cmaSlopes = mutableListOf<Double>()
        val contSlopes = mutableListOf<Double>()
        val avoidSlopes = mutableListOf<Double>()
        val asymMaxVals = mutableListOf<Double>()
        val asymMidVals = mutableListOf<Double>()
        val disruptMaxVals = mutableListOf<Double>()
        val disruptMidVals = mutableListOf<Double>()

        val pooledRandomSlopes = mutableListOf<Double>()
        val pooledRandomAsyms = mutableListOf<Double>()
        var sumCellLatency = 0.0

        for (run in cellRuns) {
            sumCellLatency += (run["latency_ms"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
            val slopes = run["slopes"] as? JsonObject
            val summary = run["summary"] as? JsonObject
            slopes?.get("continue_minus_avoid")?.let { it as? JsonObject }?.get("slope")
                ?.let { (it as? JsonPrimitive)?.doubleOrNull }?.let { cmaSlopes += it }
            slopes?.get("continue")?.let { it as? JsonObject }?.get("slope")
                ?.let { (it as? JsonPrimitive)?.doubleOrNull }?.let { contSlopes += it }
            slopes?.get("avoid")?.let { it as? JsonObject }?.get("slope")
                ?.let { (it as? JsonPrimitive)?.doubleOrNull }?.let { avoidSlopes += it }

            val asymMax = (run["asymmetry_max_dose"] as? JsonPrimitive)?.doubleOrNull
                ?: (summary?.get("asymmetry_max_dose") as? JsonPrimitive)?.doubleOrNull
            if (asymMax != null) asymMaxVals += asymMax

            val asymMid = (run["asymmetry_mid_dose"] as? JsonPrimitive)?.doubleOrNull
                ?: (summary?.get("asymmetry_mid_dose") as? JsonPrimitive)?.doubleOrNull
            if (asymMid != null) asymMidVals += asymMid

            val disruptMax = (run["symmetric_disruption_max_dose"] as? JsonPrimitive)?.doubleOrNull
                ?: (summary?.get("symmetric_disruption_max_dose") as? JsonPrimitive)?.doubleOrNull
            if (disruptMax != null) disruptMaxVals += disruptMax

            val disruptMid = (run["symmetric_disruption_mid_dose"] as? JsonPrimitive)?.doubleOrNull
                ?: (summary?.get("symmetric_disruption_mid_dose") as? JsonPrimitive)?.doubleOrNull
            if (disruptMid != null) disruptMidVals += disruptMid

            val rCtrls = run["random_controls"] as? JsonArray
            rCtrls?.forEach { ctrlEl ->
                val ctrlObj = ctrlEl as? JsonObject ?: return@forEach
                val cSlopes = ctrlObj["slopes"] as? JsonObject
                val rCma = (cSlopes?.get("continue_minus_avoid") as? JsonObject)
                    ?.get("slope")?.let { (it as? JsonPrimitive)?.doubleOrNull }
                    ?: (cSlopes?.get("continue") as? JsonObject)
                        ?.get("slope")?.let { (it as? JsonPrimitive)?.doubleOrNull }
                if (rCma != null) pooledRandomSlopes += rCma
                val rAsym = (ctrlObj["asymmetry_max_dose"] as? JsonPrimitive)?.doubleOrNull
                if (rAsym != null) pooledRandomAsyms += rAsym
            }
        }

        val cmaMean = cmaSlopes.takeIf { it.isNotEmpty() }?.average()
        val contMean = contSlopes.takeIf { it.isNotEmpty() }?.average()
        val avoidMean = avoidSlopes.takeIf { it.isNotEmpty() }?.average()
        val asymMaxMean = asymMaxVals.takeIf { it.isNotEmpty() }?.average()
        val asymMidMean = asymMidVals.takeIf { it.isNotEmpty() }?.average()
        val disruptMaxMean = disruptMaxVals.takeIf { it.isNotEmpty() }?.average()
        val disruptMidMean = disruptMidVals.takeIf { it.isNotEmpty() }?.average()

        // Group runs by zone pair in appearance order.
        val pairOrder = LinkedHashMap<Pair<String, String>, MutableList<JsonObject>>()
        for (run in cellRuns) {
            val zs = (run["zone_s"] as? JsonPrimitive)?.content ?: "?"
            val zu = (run["zone_u"] as? JsonPrimitive)?.content ?: "?"
            pairOrder.getOrPut(zs to zu) { mutableListOf() }.add(run)
        }

        val pairSummaries = buildJsonArray {
            for ((pair, pRuns) in pairOrder) {
                val pCma = pRuns.mapNotNull {
                    (it["slopes"] as? JsonObject)?.get("continue_minus_avoid")?.jsonObject?.get("slope")?.jsonPrimitive?.doubleOrNull
                }
                val pCont = pRuns.mapNotNull {
                    (it["slopes"] as? JsonObject)?.get("continue")?.jsonObject?.get("slope")?.jsonPrimitive?.doubleOrNull
                }
                val pAvoid = pRuns.mapNotNull {
                    (it["slopes"] as? JsonObject)?.get("avoid")?.jsonObject?.get("slope")?.jsonPrimitive?.doubleOrNull
                }
                val pAsymMax = pRuns.mapNotNull {
                    (it["asymmetry_max_dose"] as? JsonPrimitive)?.doubleOrNull
                }
                val pAsymMid = pRuns.mapNotNull {
                    (it["asymmetry_mid_dose"] as? JsonPrimitive)?.doubleOrNull
                }
                val pDisruptMax = pRuns.mapNotNull {
                    (it["symmetric_disruption_max_dose"] as? JsonPrimitive)?.doubleOrNull
                }
                val swapFalseCma = pRuns.firstOrNull {
                    (it["swap_order"] as? JsonPrimitive)?.booleanOrNull == false
                }?.let {
                    (it["slopes"] as? JsonObject)?.get("continue_minus_avoid")?.jsonObject?.get("slope")?.jsonPrimitive?.doubleOrNull
                }
                val swapTrueCma = pRuns.firstOrNull {
                    (it["swap_order"] as? JsonPrimitive)?.booleanOrNull == true
                }?.let {
                    (it["slopes"] as? JsonObject)?.get("continue_minus_avoid")?.jsonObject?.get("slope")?.jsonPrimitive?.doubleOrNull
                }

                add(buildJsonObject {
                    put("zone_s", pair.first)
                    put("zone_u", pair.second)
                    put("n_runs", pRuns.size)
                    if (pCma.isNotEmpty()) put("cma_slope_mean", pCma.average())
                    if (pCont.isNotEmpty()) put("continue_slope_mean", pCont.average())
                    if (pAvoid.isNotEmpty()) put("avoid_slope_mean", pAvoid.average())
                    if (pAsymMax.isNotEmpty()) put("asymmetry_max_dose_mean", pAsymMax.average())
                    if (pAsymMid.isNotEmpty()) put("asymmetry_mid_dose_mean", pAsymMid.average())
                    if (pDisruptMax.isNotEmpty()) put("disruption_max_dose_mean", pDisruptMax.average())
                    if (swapFalseCma != null) put("swap_false_cma_slope", swapFalseCma)
                    if (swapTrueCma != null) put("swap_true_cma_slope", swapTrueCma)
                })
            }
        }

        val firstRun = cellRuns.first()
        val vecId = (reqObj["vector_id"] as? JsonPrimitive)?.content
            ?: (firstRun["vector_id"] as? JsonPrimitive)?.content.orEmpty()
        val design = (reqObj["design"] as? JsonPrimitive)?.content
            ?: (reqObj["preset"] as? JsonPrimitive)?.content ?: "fixed_text"
        val layerStart = (firstRun["layer_start"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["layer_start"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["layer"] as? JsonPrimitive)?.intOrNull ?: 0
        val layerEnd = (firstRun["layer_end"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["layer_end"] as? JsonPrimitive)?.intOrNull ?: layerStart
        val rho = (firstRun["rho"] as? JsonPrimitive)?.doubleOrNull
            ?: (reqObj["rho"] as? JsonPrimitive)?.doubleOrNull ?: 0.05
        val spliceMode = (firstRun["kv_splice_mode"] as? JsonPrimitive)?.content
            ?: (reqObj["kv_splice_mode"] as? JsonPrimitive)?.content ?: "none"
        val fillerTokens = (reqObj["filler_tokens"] as? JsonPrimitive)?.intOrNull ?: 0
        val counterbalance = (reqObj["counterbalance"] as? JsonPrimitive)?.booleanOrNull ?: true
        val nRandomPerCell = (firstRun["n_random_controls"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["n_random_controls"] as? JsonPrimitive)?.intOrNull ?: 0

        return buildJsonObject {
            put("ok", true)
            put("vector_id", vecId)
            put("design", design)
            put("layer_start", layerStart)
            put("layer_end", layerEnd)
            put("rho", rho)
            put("kv_splice_mode", spliceMode)
            put("filler_tokens", fillerTokens)
            put("counterbalance", counterbalance)
            put("n_pairs", pairOrder.size)
            put("n_runs", cellRuns.size)
            put("n_random_controls", nRandomPerCell)
            if (cmaMean != null) put("counterbalanced_cma_slope", cmaMean)
            if (contMean != null) put("counterbalanced_continue_slope", contMean)
            if (avoidMean != null) put("counterbalanced_avoid_slope", avoidMean)
            if (asymMaxMean != null) put("counterbalanced_asymmetry_max_dose", asymMaxMean)
            if (asymMidMean != null) put("counterbalanced_asymmetry_mid_dose", asymMidMean)
            if (disruptMaxMean != null) put("counterbalanced_disruption_max_dose", disruptMaxMean)
            if (disruptMidMean != null) put("counterbalanced_disruption_mid_dose", disruptMidMean)

            put("pooled_random_slopes", buildJsonArray { pooledRandomSlopes.forEach { add(JsonPrimitive(it)) } })
            if (pooledRandomSlopes.isNotEmpty() && cmaMean != null) {
                val nPool = pooledRandomSlopes.size
                val geSigned = pooledRandomSlopes.count { it >= cmaMean }
                val geAbs = pooledRandomSlopes.count { abs(it) >= abs(cmaMean) }
                put("pooled_p_val_signed_greater", (geSigned + 1.0) / (nPool + 1.0))
                put("pooled_p_val_two_sided", (geAbs + 1.0) / (nPool + 1.0))
                put("exceeds_all_random_signed", geSigned == 0)
                put("exceeds_all_random_abs", geAbs == 0)
                if (asymMaxMean != null && pooledRandomAsyms.isNotEmpty()) {
                    val geAsym = pooledRandomAsyms.count { it >= asymMaxMean }
                    put("pooled_p_val_asym_signed_greater", (geAsym + 1.0) / (pooledRandomAsyms.size + 1.0))
                }
            }
            put("pair_summaries", pairSummaries)
            put("runs", buildJsonArray { cellRuns.forEach { add(it) } })
            put("latency_ms", totalLatencyMs ?: sumCellLatency)
        }
    }

    fun enrichCalibrateDoseRequest(reqObj: JsonObject): JsonObject {
        val map = reqObj.toMutableMap()
        val existingPrompts = map["prompts"] as? JsonArray
        if (existingPrompts == null || existingPrompts.isEmpty()) {
            map["prompts"] = buildJsonArray {
                doseCalibrationPrompts.forEach { add(JsonPrimitive(it)) }
            }
        }
        return JsonObject(map)
    }

    fun benchmarksCatalogJson(
        packId: String? = null,
        steeringDir: File? = null,
        modelSteeringDir: File? = null,
    ): JsonObject {
        if (!packId.isNullOrBlank()) {
            val pack = corpusPacks[packId]
            if (pack != null) {
                return buildJsonObject {
                    put("ok", true)
                    put("pack", buildJsonObject {
                        put("id", pack.id)
                        put("label", pack.label)
                        put("description", pack.description)
                        put("positive_count", pack.positive.size)
                        put("negative_count", pack.negative.size)
                        put("neutral_count", if (pack.usesNeutralCorpus) neutralPassages.size else 0)
                        put("facets", buildJsonArray {
                            (pack.positive.map { it.facet } + pack.negative.map { it.facet })
                                .distinct()
                                .forEach { add(JsonPrimitive(it)) }
                        })
                        put("sample_positive", buildJsonArray {
                            pack.positive.take(3).forEach { p ->
                                add(buildJsonObject {
                                    put("text", p.text)
                                    put("facet", p.facet)
                                })
                            }
                        })
                        put("sample_negative", buildJsonArray {
                            pack.negative.take(3).forEach { p ->
                                add(buildJsonObject {
                                    put("text", p.text)
                                    put("facet", p.facet)
                                })
                            }
                        })
                    })
                }
            }
            return buildJsonObject {
                put("ok", false)
                put("error", "unknown benchmark pack: $packId")
            }
        }

        return buildJsonObject {
            put("ok", true)
            put("neutral_count", neutralPassages.size)
            put("dose_calibration_prompt_count", doseCalibrationPrompts.size)
            put("persistence_presets", buildJsonArray {
                listOf("fixed_text", "bare", "third_person_maya").forEach { add(JsonPrimitive(it)) }
            })
            put("default_zone_pairs", buildJsonArray {
                defaultZonePairs.forEach { (a, b) ->
                    add(buildJsonObject {
                        put("zone_s", a)
                        put("zone_u", b)
                    })
                }
            })
            put("corpus_packs", buildJsonArray {
                corpusPacks.values.forEach { pack ->
                    add(buildJsonObject {
                        put("id", pack.id)
                        put("label", pack.label)
                        put("description", pack.description)
                        put("positive_count", pack.positive.size)
                        put("negative_count", pack.negative.size)
                        put("neutral_count", if (pack.usesNeutralCorpus) neutralPassages.size else 0)
                    })
                }
            })
            put("catalog", buildJsonArray {
                vectorCatalog.forEach { entry ->
                    val slugs = listOf(entry.fileSlug) + entry.alternateSlugs
                    val installed = slugs.any { slug ->
                        if (modelSteeringDir != null) {
                            File(modelSteeringDir, "$slug.gguf").isFile
                        } else {
                            steeringDir != null && File(steeringDir, "$slug.gguf").isFile
                        }
                    }
                    add(buildJsonObject {
                        put("preset_id", entry.presetId)
                        put("display_name", entry.displayName)
                        put("negative_pole", entry.negativePole)
                        put("positive_pole", entry.positivePole)
                        put("category", entry.category.name.lowercase())
                        put("file_slug", entry.fileSlug)
                        put("alternate_slugs", buildJsonArray {
                            entry.alternateSlugs.forEach { add(JsonPrimitive(it)) }
                        })
                        put("description", entry.description)
                        put("installed", installed)
                    })
                }
            })
        }
    }

    fun parseJsonObjectOrNull(raw: String): JsonObject? = runCatching {
        compactJson.parseToJsonElement(raw).jsonObject
    }.getOrNull()
}
