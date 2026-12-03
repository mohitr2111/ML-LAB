"""Antibiotic name normalisation and stewardship metadata.

AWaRe groups follow the WHO 2023 AWaRe classification (Access / Watch / Reserve) as
closely as possible; TB drugs are outside AWaRe and get their own tiers.
Verify against the current WHO list (and your local formulary/guidelines) before any
clinical use.
"""

# --- synonym map: raw PATRIC name (lower-case) -> canonical name -----------------
SYNONYMS = {
    "rifampin": "rifampicin",
    "cotrimoxazole": "trimethoprim/sulfamethoxazole",
    "co-trimoxazole": "trimethoprim/sulfamethoxazole",
    "amoxicillin-clavulanate": "amoxicillin/clavulanic acid",
    "amoxicillin_clavulinic_acid": "amoxicillin/clavulanic acid",
    "cefuroxime/sodium": "cefuroxime",
    "cefalotin": "cephalothin",
    "ethiomide": "ethionamide",
    "para-aminosalisylic_acid": "para-aminosalicylic acid",
    "pipercillin_tazobactam": "piperacillin/tazobactam",
    "ampicillin_sulbactam": "ampicillin/sulbactam",
    "tetracyclin": "tetracycline",
    "ceftazidime_avibactam": "ceftazidime/avibactam",
    "ceftazidine": "ceftazidime",
    "benzylpenicillin": "penicillin",
    "synercid": "quinupristin/dalfopristin",
    "sulphonamides": "sulfonamides",
    "sulphonamide": "sulfonamides",
    "sulfomide": "sulfonamides",
    "sulfisoxazole": "sulfonamides",
    "sulfamethoxazole": "sulfonamides",
}

# Drug-class labels rather than drugs -> dropped
CLASS_LABELS = {"beta-lactam", "cephalosporins", "carbapenem", "aminoglycosides",
                "fluoroquinolones", "macrolides", "penicillins"}

# Used as model *inputs* only (lab surrogates / veterinary drugs), never recommended
NOT_RECOMMENDABLE = {
    "methicillin": "lab surrogate (MRSA marker)",
    "oxacillin": "lab surrogate for S. aureus; use flucloxacillin/cefazolin if susceptible",
    "cefoxitin": "MRSA screen / not first-line",
    "nalidixic acid": "screening agent for quinolone resistance",
    "ceftiofur": "veterinary only",
    "florfenicol": "veterinary only",
    "sulfonamides": "not used alone clinically",
    "telithromycin": "withdrawn in most markets",
    "mupirocin": "topical only",
    "cephalothin": "largely discontinued",
    "nicotinamide": "not an antibacterial therapy",
}

AWARE = {
    # Access
    **{d: "Access" for d in [
        "amikacin", "gentamicin", "amoxicillin", "amoxicillin/clavulanic acid", "ampicillin",
        "ampicillin/sulbactam", "penicillin", "cefazolin", "chloramphenicol", "clindamycin",
        "doxycycline", "tetracycline", "nitrofurantoin", "trimethoprim/sulfamethoxazole",
        "trimethoprim", "spectinomycin"]},
    # Watch
    **{d: "Watch" for d in [
        "azithromycin", "erythromycin", "clarithromycin", "cefuroxime", "ceftriaxone",
        "cefotaxime", "ceftazidime", "cefepime", "cefixime", "cefpirome", "cefotetan",
        "ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin", "norfloxacin",
        "meropenem", "imipenem", "ertapenem", "doripenem", "piperacillin/tazobactam",
        "piperacillin", "ticarcillin/clavulanic acid", "vancomycin", "teicoplanin",
        "tobramycin", "netilmicin", "kanamycin", "streptomycin", "fusidic acid",
        "minocycline", "fosfomycin", "temocillin", "rifabutin"]},
    # Reserve
    **{d: "Reserve" for d in [
        "aztreonam", "colistin", "polymyxin b", "tigecycline", "linezolid", "daptomycin",
        "ceftazidime/avibactam", "quinupristin/dalfopristin"]},
}

TB_FIRST_LINE = {"isoniazid", "rifampicin", "ethambutol", "pyrazinamide"}
TB_SECOND_LINE = {"moxifloxacin", "levofloxacin", "ofloxacin", "amikacin", "kanamycin",
                  "capreomycin", "streptomycin", "ethionamide", "cycloserine",
                  "para-aminosalicylic acid", "clofazimine", "linezolid", "rifabutin"}

TIER_RANK = {"Access": 0, "TB first-line": 0, "Watch": 1, "TB second-line": 1,
             "Reserve": 2, "Unclassified": 3}


def tier(drug: str, species: str) -> str:
    if species == "Mycobacterium tuberculosis":
        if drug in TB_FIRST_LINE:
            return "TB first-line"
        if drug in TB_SECOND_LINE:
            return "TB second-line"
        return "Unclassified"
    if drug == "rifampicin":  # adjunct only outside TB
        return "Watch"
    return AWARE.get(drug, "Unclassified")


def normalise(name: str) -> str | None:
    n = str(name).strip().lower()
    n = SYNONYMS.get(n, n)
    return None if n in CLASS_LABELS else n
