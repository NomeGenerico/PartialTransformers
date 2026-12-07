from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence


FIRST_NAMES = [
    "Aiden", "Elena", "Marcus", "Sora", "Lukas", "Nadia", "Tariq", "Clara",
    "Mateo", "Hana", "Julian", "Priya", "Owen", "Zara", "Victor", "Mei",
    "Caleb", "Ines", "Darius", "Freya", "Rohan", "Tessa", "Kieran", "Yuna",
]

LAST_NAMES = [
    "Vance", "Kowalski", "Okafor", "Lindqvist", "Morales", "Tanaka", "Alvarez",
    "Bhatt", "Haddad", "Novak", "Sato", "Mercer", "Castellano", "Richter",
    "mensah", "Solis", "Keller", "Nakamura", "Volkov", "Bauer", "Park", "Silva",
]

BIRTH_CITIES = [
    "Aurelia", "Brampton", "Caelum", "Dresden", "Eldoria", "Faro", "Ghent",
    "Halifax", "Iquique", "Jena", "Kobe", "Lille", "Malmo", "Nantes", "Oslo",
    "Pavia", "Quito", "Riga", "Siena", "Tallinn", "Utrecht", "Valence",
    "Wroclaw", "Xanten", "Ypres", "Zurich", "Bergen", "Cork", "Delft", "Erfurt",
    "Genoa", "Haarlem",
]

UNIVERSITIES = [
    "Northbridge Institute", "Veridian University", "Caledon College",
    "St. Jude Polytech", "Solstice Academy", "Helios University",
    "Alderbrook College", "Meridian Tech", "Vanguard University",
    "crestview Institute", "Boreal University", "Kestrel College",
    "Orchard Tech", "Halcyon University", "Foundry Institute", "Redwood College",
]

MAJORS = [
    "Astrophysics", "Bioengineering", "Computational Linguistics", "Economics",
    "Materials Science", "Applied Mathematics", "Cognitive Science", "Robotics",
    "Molecular Biology", "Environmental Engineering", "Systems Architecture",
    "Statistical Physics", "Neuroscience", "Data Engineering", "Geophysics",
    "Quantum Optics",
]

EMPLOYERS = [
    "Helios Labs", "Kestrel Dynamics", "Northstar Bio", "Vanguard Robotics",
    "Meridian Systems", "Boreal Compute", "Aether Energy", "Solstice Quantum",
    "Foundry Instruments", "Cascade Health", "Vertex Photonics", "Caledon Rail",
    "Orbital Grid", "Summit Genomics", "Lumen Analytics", "Atlas Semiconductors",
    "Cobalt Marine", "TerraWorks", "Stratos Aero", "Pinnacle Materials",
    "Nimbus Cloud", "Crestview Biotech", "Beacon Optics", "Vector Logistics",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

YEARS = list(range(1955, 2005))


@dataclass
class BioEntity:
    entity_id: int
    name: str
    birthdate: str
    birth_city: str
    university: str
    major: str
    employer: str


@dataclass
class QAProbe:
    entity_id: int
    attribute: str
    question: str
    paraphrased_question: str
    answer: str
    pool_size: int


class SynthBioGenerator:
    """Synthetic biography generator for incompressible factual recall probes."""

    def __init__(self, num_entities: int = 1000, seed: int = 1234) -> None:
        self.num_entities = num_entities
        self.seed = seed
        self.entities: List[BioEntity] = []
        self._generate_entities()

    def _generate_entities(self) -> None:
        rng = random.Random(self.seed)
        used_names = set()
        for idx in range(self.num_entities):
            while True:
                first = rng.choice(FIRST_NAMES)
                last = rng.choice(LAST_NAMES).capitalize()
                suffix = f" #{idx}" if len(used_names) >= len(FIRST_NAMES) * len(LAST_NAMES) else ""
                name = f"{first} {last}{suffix}"
                if name not in used_names:
                    used_names.add(name)
                    break

            month = rng.choice(MONTHS)
            day = rng.randint(1, 28)
            year = rng.choice(YEARS)
            birthdate = f"{month} {day}, {year}"

            self.entities.append(
                BioEntity(
                    entity_id=idx,
                    name=name,
                    birthdate=birthdate,
                    birth_city=rng.choice(BIRTH_CITIES),
                    university=rng.choice(UNIVERSITIES),
                    major=rng.choice(MAJORS),
                    employer=rng.choice(EMPLOYERS),
                )
            )

    @staticmethod
    def attribute_pool_sizes() -> Dict[str, int]:
        return {
            "birthdate": len(MONTHS) * 28 * len(YEARS),
            "birth_city": len(BIRTH_CITIES),
            "university": len(UNIVERSITIES),
            "major": len(MAJORS),
            "employer": len(EMPLOYERS),
        }

    def generate_training_prose(self) -> List[str]:
        texts: List[str] = []
        for ent in self.entities:
            prose = (
                f"{ent.name} was born on {ent.birthdate} in {ent.birth_city}. "
                f"{ent.name} studied {ent.major} at {ent.university} and later worked at {ent.employer}."
            )
            texts.append(prose)
        return texts

    def generate_qa_probes(self) -> List[QAProbe]:
        pools = self.attribute_pool_sizes()
        probes: List[QAProbe] = []
        for ent in self.entities:
            probes.extend(
                [
                    QAProbe(
                        entity_id=ent.entity_id,
                        attribute="birthdate",
                        question=f"When was {ent.name} born? Answer:",
                        paraphrased_question=f"What is the birth date of {ent.name}? Answer:",
                        answer=ent.birthdate,
                        pool_size=pools["birthdate"],
                    ),
                    QAProbe(
                        entity_id=ent.entity_id,
                        attribute="birth_city",
                        question=f"Where was {ent.name} born? Answer:",
                        paraphrased_question=f"Which city is the birthplace of {ent.name}? Answer:",
                        answer=ent.birth_city,
                        pool_size=pools["birth_city"],
                    ),
                    QAProbe(
                        entity_id=ent.entity_id,
                        attribute="university",
                        question=f"Which university did {ent.name} attend? Answer:",
                        paraphrased_question=f"Where did {ent.name} earn a degree? Answer:",
                        answer=ent.university,
                        pool_size=pools["university"],
                    ),
                    QAProbe(
                        entity_id=ent.entity_id,
                        attribute="major",
                        question=f"What did {ent.name} study? Answer:",
                        paraphrased_question=f"What was {ent.name}'s academic major? Answer:",
                        answer=ent.major,
                        pool_size=pools["major"],
                    ),
                    QAProbe(
                        entity_id=ent.entity_id,
                        attribute="employer",
                        question=f"Where did {ent.name} work? Answer:",
                        paraphrased_question=f"Which organization employed {ent.name}? Answer:",
                        answer=ent.employer,
                        pool_size=pools["employer"],
                    ),
                ]
            )
        return probes

    def generate_completion_probes(self) -> List[QAProbe]:
        """Generate declarative prefix-completion probes matching generate_training_prose()."""
        pools = self.attribute_pool_sizes()
        probes: List[QAProbe] = []
        for ent in self.entities:
            p_birth = f"{ent.name} was born on"
            p_city = f"{p_birth} {ent.birthdate} in"
            p_major = f"{p_city} {ent.birth_city}. {ent.name} studied"
            p_univ = f"{p_major} {ent.major} at"
            p_emp = f"{p_univ} {ent.university} and later worked at"
            probes.extend(
                [
                    QAProbe(ent.entity_id, "birthdate", p_birth, p_birth, ent.birthdate, pools["birthdate"]),
                    QAProbe(ent.entity_id, "birth_city", p_city, p_city, ent.birth_city, pools["birth_city"]),
                    QAProbe(ent.entity_id, "major", p_major, p_major, ent.major, pools["major"]),
                    QAProbe(ent.entity_id, "university", p_univ, p_univ, ent.university, pools["university"]),
                    QAProbe(ent.entity_id, "employer", p_emp, p_emp, ent.employer, pools["employer"]),
                ]
            )
        return probes


def compute_memorized_bits_per_param(
    probe_results: Sequence[Dict[str, object]],
    unique_non_emb_params: int,
) -> Dict[str, float]:
    """Compute exact and chance-adjusted bits of factual entropy memorized per unique non-emb param."""
    if unique_non_emb_params <= 0:
        raise ValueError("unique_non_emb_params must be positive")
    if not probe_results:
        return {
            "total_probes": 0,
            "exact_match_acc": 0.0,
            "raw_memorized_bits": 0.0,
            "chance_adjusted_bits": 0.0,
            "bits_per_param": 0.0,
            "chance_adjusted_bits_per_param": 0.0,
        }

    correct_count = 0
    raw_bits = 0.0
    adjusted_bits = 0.0

    for item in probe_results:
        pool_size = max(2, int(item["pool_size"]))
        entropy = math.log2(pool_size)
        is_correct = bool(item["correct"])
        if is_correct:
            correct_count += 1
            raw_bits += entropy
            adjusted_bits += entropy * (1.0 - 1.0 / pool_size)
        else:
            adjusted_bits -= entropy / float(pool_size)

    adjusted_bits = max(0.0, adjusted_bits)
    total = len(probe_results)
    return {
        "total_probes": float(total),
        "exact_match_acc": correct_count / float(total),
        "raw_memorized_bits": raw_bits,
        "chance_adjusted_bits": adjusted_bits,
        "bits_per_param": raw_bits / float(unique_non_emb_params),
        "chance_adjusted_bits_per_param": adjusted_bits / float(unique_non_emb_params),
    }
