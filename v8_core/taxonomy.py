# -*- coding: utf-8 -*-
"""
v8_core.taxonomy: Zero-shot classification prompts, domain taxonomy, keywords, and mapping dictionaries.
"""

from typing import List, Dict

# =============================================================================
# 1. HIERARCHICAL 2-TIER MULTI-PROMPT SIGLIP ROUTING
# =============================================================================
TIER1_BODY_PROMPTS = [
    "a photo of a primary packaging container body, bottle vessel, drinking cup, food tray container, bento lunch box, fruit container, or storage jar",
    "a photo of an empty or filled packaging container vessel for food, beverage, liquids, or cosmetics",
    "a photo of a clear transparent plastic PET bottle or drink flask with screw cap on surface",
    "a photo of a vertical packaging bottle container or drink vessel standing on table",
    "a photo of a commercial packaging container body"
]

TIER1_ACCESSORY_PROMPTS = [
    "a photo of a standalone detached bottle screw cap, small plastic closure, or flip top cap without bottle body",
    "a photo of a standalone detached plastic lid disk, flat round cup lid cover, dome lid cover, or foil seal without cup or tray",
    "a photo of a single loose packaging cap, closure lid, or dispenser pump detached from any container"
]

TIER2_CONTAINER_PROMPTS = {
    "bottle": [
        "a photo of a plastic or glass beverage bottle, mineral water bottle, or drink flask",
        "a photo of a plastic coffee drink bottle, cold brew bottle, RTD latte coffee bottle, or chilled beverage bottle with screw cap",
        "a photo of a lotion pump dispenser bottle, shampoo bottle, or liquid body wash bottle",
        "a photo of a trigger spray cleaning bottle or antiseptic liquid spray bottle",
        "a photo of a cooking oil bottle, syrup sauce bottle, or condiment squeeze bottle",
        "a photo of a clear plastic or glass cookie jar, toples kue kering canister, or snack jar canister"
    ],
    "cup": [
        "a photo of an empty transparent plastic drinking cup, disposable cold beverage cup, iced drink cup, or boba cup",
        "a photo of a disposable plastic open top drinking cup, cold beverage cup with flat straw lid, or boba cup container without bottle screw cap"
    ],
    "tray": [
        "a photo of a plastic food container tray, food packaging tray base, or thermoformed bento tray",
        "a photo of a takeaway meal box, catering lunch box, bento box container, or disposable food platter",
        "a photo of a supermarket meat packaging tray, raw poultry tray, or fresh seafood bento container",
        "a photo of a clear plastic bakery clamshell box, pastry box, or fresh fruit salad container box"
    ]
}

TIER2_ACCESSORY_PROMPTS = {
    "closure": [
        "a photo of a standalone detached bottle screw cap, small round closure, flip top cap, or dispenser pump head without bottle container",
        "a photo of a single detached plastic bottle cap or closure"
    ],
    "lid": [
        "a photo of a standalone detached plastic lid disk, round flat cup lid cover, dome lid cover, or thermoformed tray cover lid without container body",
        "a photo of a loose transparent plastic lid cover"
    ]
}

FALLBACK_CONTAINER_CLASSES = [
    "plastic bottle", "glass bottle", "drinking cup", "food tray", "plastic lid", "bottle cap", "packaging container"
]

FOCUSED_YOLO_CLASSES = {
    "bottle": ["plastic bottle", "glass bottle", "beverage bottle", "liquid container", "spray bottle", "pump bottle", "packaging bottle"],
    "jar": ["clear plastic cookie jar", "glass food jar", "storage canister", "canister jar with screw cap", "toples kue", "packaging jar"],
    "cup": ["disposable plastic drinking cup", "takeaway beverage cup", "coffee cup tumbler", "transparent plastic cup", "boba cup"],
    "tray": ["plastic food packaging tray", "takeaway meal box", "bento lunch box tray", "clamshell plastic box", "food container tray base"],
    "closure": ["bottle screw cap", "plastic bottle closure", "flip top cap", "dispenser pump head", "small round bottle cap"],
    "lid": ["plastic cup lid cover", "flat round lid disk", "dome lid cup cover", "thermoformed tray lid", "transparent plastic cover lid"]
}

# =============================================================================
# 2. BOTTLE FUNCTION DOMAINS & KEYWORDS
# =============================================================================
BOTTLE_FUNCTION_DOMAINS = {
    # Home Care
    "dishwashing_liquid": [
        "a bottle of dishwashing liquid soap for washing plates and kitchen utensils",
        "a bottle of dish soap or dishwashing detergent liquid with lime or lemon",
        "a plastic bottle of kitchen dishwashing detergent soap",
    ],
    "glass_cleaner_spray": [
        "a trigger spray bottle of glass cleaner or window cleaning liquid",
        "a plastic trigger spray bottle of surface cleaner or window glass cleaner",
    ],
    # Food & Condiments
    "cooking_oil": [
        "a plastic bottle of cooking oil, vegetable oil, or frying oil",
        "a clear bottle of palm cooking oil or vegetable oil minyak goreng",
    ],
    "sauce_condiment": [
        "a plastic squeeze bottle of sauce, ketchup, mayonnaise, or sambal chili sauce",
        "a bottle of sweet soy sauce kecap manis or savory food condiment sauce",
    ],
    "honey_jam_syrup": [
        "a bottle or jar of honey madu, pancake syrup, or sweet fruit jam",
        "a squeeze bottle of pure natural honey madu or sweet dessert syrup",
    ],
    "spices_seasoning": [
        "a glass or plastic spice jar of seasoning, herbs, salt, or pepper with bamboo lid",
        "a spice jar of kitchen seasonings, chili powder, herbs, salt, or pepper",
    ],
    # Jars & Dry Snacks
    "cookies_biscuit": [
        "a plastic toples jar filled with cookies, nastar, kue kering, or cheese sticks",
        "a clear plastic jar of butter cookies, baked biscuits, or nastar holiday treats",
    ],
    "wafer_roll_canister": [
        "a clear cylindrical canister of wafer rolls, stick biscuits, or astor",
        "a plastic cylinder jar container filled with chocolate wafer sticks or astor",
    ],
    "candy_sweets": [
        "a plastic candy jar of sweets, chocolate candies, gummies, or dry snacks",
        "a clear jar filled with colorful confectionery sweets, candies, or crackers",
    ],
    # Beverages
    "coffee_cold_brew": [
        "a bottle of coffee, cold brew, iced latte, or milk coffee drink",
        "a plastic bottle of chilled brewed coffee, latte, or espresso",
    ],
    "juice_smoothie": [
        "a bottle of fresh fruit juice, orange juice, or fruit smoothie beverage",
        "a plastic bottle of fruit juice, fruit punch, or fruit tea drink",
    ],
    "milk_yogurt": [
        "a bottle of fresh drinking milk, flavored milk, or yogurt drink",
        "a plastic bottle of milk tea, fresh cow milk, or drinkable yogurt",
    ],
    "amdk_water": [
        "a plastic bottle of mineral water, pure drinking water AMDK, or spring water",
        "a transparent plastic bottle of clear drinking mineral water",
    ],
    # Personal Care
    "hand_sanitizer": [
        "a bottle of hand sanitizer gel or liquid with pump or flip top cap",
        "a disinfectant hand sanitizer bottle on a table or counter",
    ],
    "liquid_soap_bodywash": [
        "a bottle of liquid body wash, shower gel, or liquid hand soap with pump",
        "a bathroom bottle of body wash, bath foam soap, or hand wash soap",
    ],
    "shampoo_haircare": [
        "a bottle of hair shampoo, hair conditioner, hair tonic, or hair oil",
        "a plastic bottle of hair care shampoo or hair conditioner",
    ],
    "lotion_skincare": [
        "a bottle of cosmetic body lotion, skincare moisturizer, serum, or face cream",
        "a beauty skincare bottle of body lotion or facial skincare",
    ],
    "perfume_bodymist": [
        "a bottle of perfume, fragrance, body mist, or scented body spray",
        "a spray bottle of aromatic perfume or cosmetic body mist",
    ],
    "baby_oil_telon": [
        "a bottle of baby oil, minyak telon, or minyak kayu putih",
        "a small bottle of herbal baby oil, eucalyptus oil, or minyak telon",
    ],
    # Pharmaceutical
    "capsule_tablet_pills": [
        "a medicine bottle of pills, tablets, capsules, or herbal vitamin supplements",
        "a white or amber plastic pharmaceutical bottle of capsules or tablets",
    ],
    "cough_syrup_liquid_med": [
        "a bottle of liquid cough syrup, OBH, liquid herbal medicine, or liquid remedy",
        "a pharmaceutical bottle of liquid medicine or cough syrup",
    ],
    "mouthwash": [
        "a bottle of mouthwash or dental oral rinse liquid",
        "a clear plastic bottle of mint mouthwash or oral antiseptic wash",
    ],
    # Chemical & Automotive
    "agrochemical_fertilizer_pesticide": [
        "a plastic chemical bottle of agricultural liquid fertilizer pupuk cair or plant nutrients",
        "a plastic bottle of agricultural pesticide pestisida, insecticide, or crop chemical",
        "a plastic bottle or jerrycan for chemical fertilizer pupuk, pesticide, or plant care",
    ],
    "automotive_battery_water": [
        "a plastic bottle of car or motorcycle battery water air aki air accu",
        "a clear plastic bottle of automotive battery water air aki or demineralized water",
        "a bottle of automotive vehicle battery water air accu or radiator coolant liquid",
    ],
    "clean_empty_container": [
        "an empty clean plastic bottle with no liquid inside",
        "a studio photo of an empty transparent or white bottle",
    ],
}

BOTTLE_FUNCTION_KEYWORDS = {
    "dishwashing_liquid": [
        "dishwash", "cuci piring", "sabun piring", "sabun cuci piring", "cupir", "dish soap", "dwf", "sunlight"
    ],
    "glass_cleaner_spray": [
        "pembersih kaca", "glass cleaner", "pembersih lantai", "karbol", "cleaning spray", "surface cleaner", "spray"
    ],
    "cooking_oil": [
        "minyak goreng", "minyak sayur", "minyak kelapa", "minyak"
    ],
    "sauce_condiment": [
        "saus", "kecap", "sambel", "sambal", "mayonaise", "mayonnaise", "squeeze", "dressing"
    ],
    "honey_jam_syrup": [
        "madu", "syrup", "sirup", "selai"
    ],
    "spices_seasoning": [
        "bumbu", "bumbu dapur", "spice", "spice jar", "seasoning", "garam", "merica",
        "cabe bubuk", "lada", "herbs", "bawang goreng", "jar bumbu", "rempah", "jar"
    ],
    "cookies_biscuit": [
        "kue kering", "nastar", "almond cookies", "cheese stick", "sagu keju", "toples kue", "cookies", "biskuit"
    ],
    "wafer_roll_canister": [
        "astor", "wafer stik", "wafer roll", "wafer", "canister", "egg rol", "silinder", "cylinder"
    ],
    "candy_sweets": [
        "permen", "candy", "coklat", "gulali", "snack", "kerupuk", "fish jar"
    ],
    "coffee_cold_brew": [
        "kopi", "cold brew", "latte", "espresso", "kopi susu"
    ],
    "juice_smoothie": [
        "juice", "jus", "jus buah", "fruit punch", "teh buah", "beverage"
    ],
    "milk_yogurt": [
        "susu", "yogurt", "milk tea", "jelly drink"
    ],
    "amdk_water": [
        "amdk", "air mineral", "air zam-zam", "air zam"
    ],
    "hand_sanitizer": [
        "hand sanitizer", "disinfektan", "sanitizer"
    ],
    "liquid_soap_bodywash": [
        "sabun mandi cair", "sabun mandi", "sabun cuci tangan"
    ],
    "shampoo_haircare": [
        "shampo", "hair oil", "hair mist", "hair tonic"
    ],
    "lotion_skincare": [
        "body lotion", "serum", "face mist", "skincare", "pelembab", "body butter", "krim"
    ],
    "perfume_bodymist": [
        "parfum", "body mist", "perfume"
    ],
    "baby_oil_telon": [
        "minyak telon", "minyak kayu putih", "baby oil"
    ],
    "capsule_tablet_pills": [
        "kapsul", "tablet", "herbal", "vitamin"
    ],
    "cough_syrup_liquid_med": [
        "obat cair", "obh", "obat batuk", "jamu"
    ],
    "mouthwash": [
        "mouthwash", "obat kumur"
    ],
    "agrochemical_fertilizer_pesticide": [
        "pupuk", "pupuk cair", "pestisida", "pesticide", "insektisida", "herbisida", "cairan kimia", "agro", "tanaman", "pertanian", "chemical"
    ],
    "automotive_battery_water": [
        "air aki", "air accu", "aki", "accu", "battery water", "yuasa", "air baterai", "radiator", "coolant", "otomotif"
    ],
}

BOTTLE_DOMAIN_TO_CATEGORY = {
    "dishwashing_liquid": "Home Care",
    "glass_cleaner_spray": "Home Care",
    "cooking_oil": "Food",
    "sauce_condiment": "Food",
    "honey_jam_syrup": "Beverage",
    "spices_seasoning": "Jar",
    "cookies_biscuit": "Jar",
    "wafer_roll_canister": "Jar",
    "candy_sweets": "Jar",
    "coffee_cold_brew": "Beverage",
    "juice_smoothie": "Beverage",
    "milk_yogurt": "Beverage",
    "amdk_water": "Beverage",
    "hand_sanitizer": "Personal Care",
    "liquid_soap_bodywash": "Personal Care",
    "shampoo_haircare": "Personal Care",
    "lotion_skincare": "Personal Care",
    "perfume_bodymist": "Personal Care",
    "baby_oil_telon": "Personal Care",
    "capsule_tablet_pills": "Pharmaceutical",
    "cough_syrup_liquid_med": "Pharmaceutical",
    "mouthwash": "Pharmaceutical",
    "agrochemical_fertilizer_pesticide": "Chemical",
    "automotive_battery_water": "Chemical",
}

BOTTLE_DOMAIN_TITLES = {
    "dishwashing_liquid": "Sabun Cuci Piring (Dishwashing)",
    "glass_cleaner_spray": "Pembersih Kaca & Permukaan",
    "cooking_oil": "Minyak Goreng & Sayur",
    "sauce_condiment": "Saus, Kecap & Sambal",
    "honey_jam_syrup": "Madu, Syrup & Selai",
    "spices_seasoning": "Bumbu Dapur & Rempah (Spices)",
    "cookies_biscuit": "Kue Kering & Nastar (Cookies)",
    "wafer_roll_canister": "Astor & Wafer Stik (Canister)",
    "candy_sweets": "Permen, Coklat & Snack",
    "coffee_cold_brew": "Kopi, Cold Brew & Latte",
    "juice_smoothie": "Jus Buah & Minuman Segar",
    "milk_yogurt": "Susu & Yogurt Drink",
    "amdk_water": "Air Mineral (AMDK)",
    "hand_sanitizer": "Hand Sanitizer & Disinfektan",
    "liquid_soap_bodywash": "Sabun Mandi Cair & Cuci Tangan",
    "shampoo_haircare": "Shampo & Perawatan Rambut",
    "lotion_skincare": "Body Lotion & Skincare",
    "perfume_bodymist": "Parfum & Body Mist",
    "baby_oil_telon": "Minyak Telon & Baby Oil",
    "capsule_tablet_pills": "Kapsul, Tablet & Vitamin",
    "cough_syrup_liquid_med": "Obat Cair & OBH Batuk",
    "mouthwash": "Obat Kumur (Mouthwash)",
    "agrochemical_fertilizer_pesticide": "Pupuk Cair & Pestisida Pertanian (Agrochemical)",
    "automotive_battery_water": "Air Aki & Air Accu Otomotif (Battery Water)",
    "clean_empty_container": "Botol Studio / Prototipe Polos",
}

JAR_SUBTYPE_PROMPTS = [
    "a wide-mouth plastic jar, tub, or toples canister container for cookies, spices, coconut oil, paste, or cream",
    "a plastic bottle with narrow neck for liquid beverage, water, cooking oil, dish soap, or lotion"
]

JAR_KEY_ALIAS = {
    "cookies": "cookies_biscuit",
    "cookie": "cookies_biscuit",
    "biscuit": "cookies_biscuit",
    "biskuit": "cookies_biscuit",
    "nastar": "cookies_biscuit",
    "kue_kering": "cookies_biscuit",
    "kue": "cookies_biscuit",
    "toples_kue": "cookies_biscuit",
    "sagu_keju": "cookies_biscuit",
    "almond_cookies": "cookies_biscuit",
    "crystal_jar": "cookies_biscuit",
    "bumbu": "spices_seasoning",
    "bumbu_dapur": "spices_seasoning",
    "spice": "spices_seasoning",
    "spices": "spices_seasoning",
    "seasoning": "spices_seasoning",
    "sambal": "spices_seasoning",
    "sambel": "spices_seasoning",
    "rempah": "spices_seasoning",
    "bawang_goreng": "spices_seasoning",
    "jar_bumbu": "spices_seasoning",
    "permen": "candy_sweets",
    "candy": "candy_sweets",
    "candies": "candy_sweets",
    "coklat": "candy_sweets",
    "chocolate": "candy_sweets",
    "snack": "candy_sweets",
    "cemilan": "candy_sweets",
    "kerupuk": "candy_sweets",
    "candy_snack": "candy_sweets",
    "gulali": "candy_sweets",
    "astor": "wafer_roll_canister",
    "wafer": "wafer_roll_canister",
    "wafer_roll": "wafer_roll_canister",
    "canister": "wafer_roll_canister",
    "egg_roll": "wafer_roll_canister",
    "sosis": "wafer_roll_canister",
    "selai": "honey_jam_syrup",
    "madu": "honey_jam_syrup",
    "jam": "honey_jam_syrup",
    "honey": "honey_jam_syrup",
    "jam_honey": "honey_jam_syrup",
    "honey_jam": "honey_jam_syrup",
    "krim": "lotion_skincare",
    "cream": "lotion_skincare",
    "lulur": "lotion_skincare",
    "body_butter": "lotion_skincare",
    "cosmetic_cream": "lotion_skincare",
    "clean": "clean_empty_container",
    "empty": "clean_empty_container",
    "toples": "clean_empty_container",
    "jar": "clean_empty_container",
}

JAR_SPECIFIC_DOMAINS = {
    "cookies_biscuit",
    "spices_seasoning",
    "wafer_roll_canister",
    "candy_sweets",
}

# =============================================================================
# 3. TRAY FUNCTION DOMAINS & KEYWORDS
# =============================================================================
TRAY_FUNCTION_DOMAINS = {
    "raw_meat_poultry": [
        "fresh raw meat, beef slices, chicken poultry, or raw steak in plastic food packaging tray",
        "fresh cuts of raw beef, chicken meat, or butcher poultry on food packaging tray",
    ],
    "frozen_food_dimsum": [
        "frozen dimsum, siomay, meatballs bakso, seafood, or frozen processed food in tray",
        "frozen food packaging, frozen dumplings, or frozen seafood in container tray",
    ],
    "fresh_cut_fruits": [
        "fresh cut fruits, sliced melon, watermelon, pineapple, or mixed sliced fruit in clear container",
        "freshly sliced fruits, fruit cocktail, or cut melon in clear food container",
    ],
    "salad_vegetables": [
        "fresh vegetable salad, deli greens, sliced vegetables, or garden salad in clamshell tray",
        "fresh salad greens, shredded cabbage, lettuce, or veggie salad in clear container",
    ],
    "disposable_plate": [
        "disposable round plastic food plates or party plates for catering and dining events",
        "a stack of white or colored disposable plastic dinner plates",
    ],
    "egg_tray": [
        "chicken eggs inside plastic egg tray packaging or clear egg carton container",
        "transparent plastic egg box with individual compartments for chicken eggs",
    ],
    "brownies_lapis_cake": [
        "brownies, chocolate fudge cake, bolu lapis, or snack cake in clear plastic clamshell container",
        "slices of brownies, bolu cake, or sweet layered cake in plastic box",
    ],
    "chiffon_cake": [
        "chiffon cake, bolu sifon, or round sponge cake in clear plastic container",
        "a tall round chiffon cake or sponge cake in transparent plastic packaging",
    ],
    "bread_bakery_pastry": [
        "bakery bread loaf, toast, croissants, danish pastry, or sweet buns in plastic container",
        "fresh baked bread, rolls, croissants, or bakery pastry in clear container",
    ],
    "fried_rice_noodles_canteen": [
        "fried rice, fried noodles mie goreng, kwetiau, or canteen food in plastic takeaway container",
        "cooked noodles, mie goreng, or fried rice meal in clear plastic container",
    ],
    "bento_mealbox_catering": [
        "bento lunch box, rice meal with side dishes, or catering food box with compartments",
        "meal box with separated compartments for rice, meat, and vegetables",
    ],
    "dessert_pudding_jelly": [
        "sweet pudding, jelly, fla puding, or dessert cups in clear plastic container",
        "creamy pudding, custard dessert, or fruit jelly in plastic dessert cup",
    ],
    "clean_empty_tray": [
        "clean empty transparent plastic packaging container without any food inside",
        "empty transparent plastic food tray or clamshell prototype on plain white background",
    ],
}

TRAY_FUNCTION_KEYWORDS = {
    "raw_meat_poultry": ["daging", "meat", "sapi", "mentah"],
    "frozen_food_dimsum": ["makanan beku", "dimsum", "bakso", "seafood", "frozen"],
    "fresh_cut_fruits": ["buah potong", "fresh cut fruit", "melon", "semangka", "pepaya"],
    "salad_vegetables": ["salad buah", "salad sayuran", "salad", "sayuran"],
    "disposable_plate": ["piring sekali pakai", "piring plastik", "piring", "plate", "catering"],
    "egg_tray": ["kemasan telur", "telur", "egg tray", "egg carton"],
    "brownies_lapis_cake": ["brownies", "kue bolu", "kue lapis", "kue jajanan pasar", "cake"],
    "chiffon_cake": ["bolu sifon", "chiffon", "chiffon cake"],
    "bread_bakery_pastry": ["roti", "bun", "pastry", "biskuit", "kue almond cheese", "bakery"],
    "fried_rice_noodles_canteen": ["kwetiau", "mie", "mie goreng", "nasi goreng", "kantin"],
    "bento_mealbox_catering": ["nasi kotak", "kotak makan", "pembungkus makanan", "take away box", "bento", "catering"],
    "dessert_pudding_jelly": ["dessert", "pudding", "puding", "fla puding", "jelly"],
}

TRAY_DOMAIN_TITLES = {
    "raw_meat_poultry": "Daging Mentah & Unggas",
    "frozen_food_dimsum": "Dimsum & Makanan Beku",
    "fresh_cut_fruits": "Buah Potong Segar",
    "salad_vegetables": "Salad Buah & Sayuran",
    "disposable_plate": "Piring Plastik Sekali Pakai",
    "egg_tray": "Kemasan Telur (Egg Tray)",
    "brownies_lapis_cake": "Brownies & Bolu Lapis",
    "chiffon_cake": "Bolu Sifon (Chiffon Cake)",
    "bread_bakery_pastry": "Roti & Pastry Bakery",
    "fried_rice_noodles_canteen": "Mie Goreng & Kwetiau Kantin",
    "bento_mealbox_catering": "Nasi Kotak & Bento Catering",
    "dessert_pudding_jelly": "Dessert, Puding & Fla",
    "clean_empty_tray": "Tray Polos / Prototipe Bersih",
}

TRAY_DOMAIN_ICONS = {
    "raw_meat_poultry": "🥩",
    "frozen_food_dimsum": "🥟",
    "fresh_cut_fruits": "🍉",
    "salad_vegetables": "🥗",
    "disposable_plate": "🍽️",
    "egg_tray": "🥚",
    "brownies_lapis_cake": "🍫",
    "chiffon_cake": "🍰",
    "bread_bakery_pastry": "🥐",
    "fried_rice_noodles_canteen": "🍜",
    "bento_mealbox_catering": "🍱",
    "dessert_pudding_jelly": "🍮",
    "clean_empty_tray": "✨",
}

TRAY_INTENT_BM25_QUERY = {
    "raw_meat_poultry": "daging sapi poultry meat fresh raw fillet slice steak butcher",
    "frozen_food_dimsum": "makanan beku dimsum bakso seafood frozen processed",
    "fresh_cut_fruits": "buah potong sliced fruit fresh semangka melon pepaya buah segar harvest jeruk apel",
    "salad_vegetables": "salad buah salad sayuran fresh garden salad sayuran selada harvest",
    "disposable_plate": "piring sekali pakai piring plastik disposable dinner plate catering",
    "egg_tray": "kemasan telur telor bebek ayam egg carton butir kompartemen",
    "brownies_lapis_cake": "brownies kue bolu kue lapis kue jajanan pasar cake",
    "chiffon_cake": "bolu sifon chiffon cake sponge cake",
    "bread_bakery_pastry": "roti bun bakery pastry biskuit kue almond cheese",
    "fried_rice_noodles_canteen": "kwetiau mie mie goreng nasi goreng kantin",
    "bento_mealbox_catering": "nasi kotak kotak makan pembungkus makanan take away box bento catering katering bento box",
    "dessert_pudding_jelly": "dessert pudding puding fla puding jelly",
}

TRAY_KEY_ALIAS = {
    "meat": "raw_meat_poultry",
    "bakery": "bread_bakery_pastry",
    "eggs": "egg_tray",
    "fruits": "fresh_cut_fruits",
    "fruit": "fresh_cut_fruits",
    "bento": "bento_mealbox_catering",
    "dessert": "dessert_pudding_jelly",
    "chocolate": "dessert_pudding_jelly",
    "chocolate_pralines_candy": "dessert_pudding_jelly",
    "clean": "clean_empty_tray",
    "harvest": "fresh_cut_fruits",
    "buah": "fresh_cut_fruits",
    "salad": "salad_vegetables",
    "sayuran": "salad_vegetables",
}

# =============================================================================
# 4. CUP SUBTYPES & KEYWORDS
# =============================================================================
CUP_KEY_ALIAS = {
    "yogurt_cup": "yogurt_cup",
    "yogurt": "yogurt_cup",
    "yoghurt": "yogurt_cup",
    "dessert_cup": "yogurt_cup",
    "dessert": "yogurt_cup",
    "pudding_cup": "yogurt_cup",
    "pudding": "yogurt_cup",
    "puding": "yogurt_cup",
    "fla_puding": "yogurt_cup",
    "ice_cream_cup": "yogurt_cup",
    "ice_cream": "yogurt_cup",
    "es_krim": "yogurt_cup",
    "ryc": "yogurt_cup",
    "cup_8oz": "yogurt_cup",
    "u_shape": "u_shape",
    "u-shape": "u_shape",
    "u_cup": "u_shape",
    "u cup": "u_shape",
    "oval_cup": "u_shape",
    "oval": "u_shape",
    "round_bottom": "u_shape",
    "flat_bottom": "flat_bottom",
    "flat": "flat_bottom",
    "standard": "flat_bottom",
    "flat_cup": "flat_bottom",
}

CUP_GENERAL_BEVERAGE_TERMS = {
    "cup",
    "coffee_cup",
    "coffee",
    "kopi",
    "boba_cup",
    "boba",
    "drink_cup",
    "drink",
    "beverage_cup",
    "beverage",
    "tea_cup",
    "milk_tea",
}

CUP_SUBTYPES = {
    "flat_bottom",
    "u_shape",
    "yogurt_cup",
}

COMPANION_CATEGORY_MAP = {
    "bottle": "closure",
    "jar": "closure",
    "cup": "lid",
    "tray": "lid",
    "closure": "bottle",
    "lid": "cup"
}
