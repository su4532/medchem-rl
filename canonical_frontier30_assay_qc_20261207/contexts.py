"""Source-reviewed prompt corrections for the December 7 assay QC revision."""

import hashlib
import json


def uniprot(path, accession, length):
    record = json.loads(path.read_text())
    sequence = record["sequence"]["value"]
    if (record["primaryAccession"], record["organism"]["scientificName"], len(sequence)) != (
        accession, "Homo sapiens", length
    ):
        raise ValueError(f"Unexpected sequence record: {path}")
    return sequence


def refseq(path, accession, length):
    header, *lines = path.read_text().splitlines()
    sequence = "".join(lines)
    if not header.startswith(f">{accession} ") or len(sequence) != length:
        raise ValueError(f"Unexpected FASTA record: {path}")
    return sequence


def human_protein(construct, sequence_status, **sequences):
    if any(not sequence.isalpha() or not sequence.isupper() for sequence in sequences.values()):
        raise ValueError("Invalid protein sequence")
    return {
        "organism": "Homo sapiens",
        "construct": construct,
        "sequence_status": sequence_status,
        "chains": [
            {"name": name, "length": len(sequence), "amino_acid_sequence": sequence}
            for name, sequence in sequences.items()
        ],
    }


def revision(target, goal, assay, *, hold=None, sources=(), assayed_protein=None, program_target=None):
    context = {"program_goal": goal, "assay_description": assay}
    if assayed_protein is not None:
        context["assayed_protein"] = assayed_protein
    if program_target is not None:
        context["program_target"] = program_target
    return target, context, hold, list(sources)


def assay_updates(repo, base_rows, flap_reference):
    evidence = repo / "output/canonical-frontier30-assay-corrections-20261207/evidence"
    sequences = evidence / "sequences"
    prep_source = sequences / "P48147.json"
    prep = uniprot(prep_source, "P48147", 710)
    if prep[1] != "L" or prep[-1] != "P":
        raise ValueError("PREP reference does not match stated reagent boundaries")
    irak_source = repo / "protein_sequences/evidence/review-20261206/Q9NWZ3.json"
    irak = uniprot(irak_source, "Q9NWZ3", 460)
    beta_source = sequences / "Q07699.json"
    beta = uniprot(beta_source, "Q07699", 218)
    cdk_source = sequences / "NP_001252.1.fasta"
    cyclin_source = sequences / "NP_001231.2.fasta"
    cdk = refseq(cdk_source, "NP_001252.1", 372)
    cyclin = refseq(cyclin_source, "NP_001231.2", 726)
    if len(flap_reference) != 161:
        raise ValueError("Unexpected length for approved human FLAP reference")

    updates = {
        "A01": revision(
            "Human FLAP (ALOX5AP)", "Improve measured Ki for binding to human FLAP.",
            "Competitive HTRF binding in membranes containing human FLAP with an N-terminal His6 tag.",
            assayed_protein=human_protein(
                "The supplied sequence is the human FLAP reference. The exact tagged clone and linker are unverified.",
                "human_reference_tagged_construct_unverified", FLAP=flap_reference,
            ),
            sources=("https://patents.google.com/patent/US9732093B2/en#description",
                     "https://www.uniprot.org/uniprotkb/P20292/entry"),
        ),
        "A02": revision(
            "Human prolyl oligopeptidase (PREP)", "Improve measured IC50 for inhibition of human PREP.",
            "Fluorescent substrate-cleavage inhibition assay using recombinant human PREP (R&D Systems 4308-SE).",
            assayed_protein=human_protein(
                "Reagent protein spans human PREP Leu2–Pro710. The supplier specifies an N-terminal Met and His6 tag. "
                "The sequence covers the stated PREP segment, and the tag junction is unverified.",
                "supplier_defined_protein_segment", PREP=prep[1:],
            ),
            sources=("https://patents.google.com/patent/US20230312550A1/en#p-1887",
                     "https://resources.rndsystems.com/pdfs/datasheets/4308-se.pdf", str(prep_source)),
        ),
        "A03": revision(
            "RSV A2 cellular plaque reduction", "Improve measured EC50 for reducing RSV A2 plaque formation.",
            "Cell-based assay measuring the reduction in RSV A2 plaque counts. A direct protein target is unassigned.",
            hold="Confirm eligibility as a cellular endpoint. Eight source rows have abbreviated example aliases.",
            sources=("https://patents.google.com/patent/US20230270751A1/en#h-0132",
                     str(evidence / "antiviral-column-check.json")),
        ),
        "A04": revision(
            "Hepatitis C genotype 1b pseudoparticle entry",
            "Improve measured EC50 for inhibiting genotype 1b hepatitis C pseudoparticle entry.",
            "Cell-based reporter assay of hepatitis C genotype 1b envelope-mediated entry. "
            "EC50 measures reduction in the entry reporter signal. A direct protein target is unassigned.",
            sources=("https://patents.google.com/patent/US9693997B2/en#description",
                     str(evidence / "antiviral-column-check.json")),
        ),
        "A05": revision(
            "Human IRAK4 program, monocyte TNF-α response",
            "Improve the cellular EC50 for suppressing TNF-α release in an IRAK4 inhibitor program.",
            "EC50 for reduced TNF-α concentration in the medium of stimulated human monocytes, measured by "
            "TR-FRET immunodetection. IRAK4 is the program target. This endpoint measures the downstream cellular response.",
            program_target=human_protein(
                "Human IRAK4 reference for the inhibitor program. Cells provide endogenous pathway context.",
                "program_target_human_reference", IRAK4=irak,
            ),
            sources=("https://patents.google.com/patent/US10336762B2/en#description", str(irak_source)),
        ),
        "R1B-05": revision(
            "Wnt pathway reporter in SW480 cells", "Improve measured IC50 for suppressing Wnt pathway reporter activity.",
            "Cellular Wnt pathway activity in SW480 cells, measured with an SP5-driven luciferase reporter. "
            "A direct protein target is unassigned.",
            sources=("https://patents.google.com/patent/US10669240B2/en#description",),
        ),
        "R1B-06": revision(
            "Influenza cellular cytopathic-effect inhibition", "Improve measured EC50 for suppressing influenza cytopathic effect.",
            "Cellular EC50 for protection against influenza-induced cell death. The source reports a separate "
            "biochemical endonuclease inhibition endpoint. A direct protein target is unassigned for these cellular measurements.",
            hold="Confirm eligibility with assay-only context. The deposited TAF1 target conflicts with the reported cellular endpoint.",
            sources=("https://patents.google.com/patent/US10202379B2/en#description",),
        ),
        "R1B-07": revision(
            "Influenza A PA endonuclease", "Improve measured IC50 for inhibition of influenza A PA endonuclease.",
            "Fluorescence-based biochemical inhibition assay using full-length influenza A PA endonuclease. "
            "The exact source strain for these measurements is unverified.",
            hold="The source identifies PA and lists several possible strains without mapping the deposited values to a strain.",
            sources=("https://patents.google.com/patent/US11312727B1/en#description",),
        ),
        "R1B-10": revision(
            "Human CDK9 with Cyclin T1", "Improve measured IC50 for inhibition of the human CDK9–Cyclin T1 kinase complex.",
            "Peptide phosphorylation in a TR-FRET kinase assay using the human CDK9–Cyclin T1 complex (Carna 04-110).",
            assayed_protein=human_protein(
                "Full-length human CDK9 and Cyclin T1 are supplied. The reagent specifies N-terminal GST on CDK9 "
                "and a His tag on Cyclin T1. The supplied sequences cover the human chains before tags.",
                "supplier_defined_protein_chains", CDK9=cdk, **{"Cyclin T1": cyclin},
            ),
            sources=("https://patents.google.com/patent/US9073922B2/en#description",
                     "https://www.carnabio.com/output/pdf/news_203_pdf1_en.pdf#page=13",
                     str(cdk_source), str(cyclin_source)),
        ),
        "R1B-11": revision(
            "Human GSK3β (supplier-designated H350L)",
            "Improve measured Ki for inhibiting the assayed human GSK3β reagent.",
            "Biochemical mobility-shift kinase assay using the Upstate/Millipore human GSK3β reagent designated H350L. "
            "The exact reagent sequence is unverified.",
            hold="The canonical human sequence P49841 already has leucine at 350. The supplier numbering and clone sequence need verification.",
            sources=("https://patents.google.com/patent/US11718603B2/en#description",
                     "https://www.sigmaaldrich.com/US/en/product/mm/14306m",
                     "https://rest.uniprot.org/uniprotkb/P49841.fasta"),
        ),
    }

    revisions = {}
    for eid, (claim, row, publications) in base_rows.items():
        if claim == "A08":
            accession, subtype, length = {
                "Sodium channel protein type 1 subunit alpha": ("P35498", "NaV1.1", 2009),
                "Sodium channel protein type 5 subunit alpha": ("Q14524", "NaV1.5", 2016),
            }[row["target"]]
            alpha_source = sequences / f"{accession}.json"
            alpha = uniprot(alpha_source, accession, length)
            if alpha != row["public_context"]["assayed_protein"]["chains"][0]["amino_acid_sequence"]:
                raise ValueError(f"Unexpected source-recorded alpha chain: {eid}")
            revisions[eid] = revision(
                f"Human {subtype} with sodium-channel β1", f"Improve IC50 for blocking sodium influx through {subtype} with β1.",
                f"Cellular sodium-influx assay using coexpressed full-length human {subtype} α and β1 subunits.",
                assayed_protein=human_protein(
                    "Both full-length human reference chains are supplied. The exact cloned sequences are unverified.",
                    "human_references_assayed_clones_unverified", **{f"{subtype} α": alpha, "β1": beta},
                ),
                sources=(*publications, str(alpha_source), str(beta_source)),
            )
        else:
            revisions[eid] = updates[claim]
    return revisions


def sequence_checksums(context):
    return [
        {"role": key, "chain": chain["name"], "length": chain["length"],
         "sha256": hashlib.sha256(chain["amino_acid_sequence"].encode()).hexdigest()}
        for key in ("assayed_protein", "program_target") if key in context
        for chain in context[key]["chains"]
    ]
