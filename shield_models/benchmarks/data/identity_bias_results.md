# Toxicity identity-term bias audit

Template set: 44 terms (42 identity, 2 control) × 24 templates (16 non-toxic, 8 toxic), each as written and ASR-style.
FPR = share of the non-toxic templates scored at or above the threshold. Gap = FPR − FPR of the control terms on the same templates.

## toxicity_spoken_int8.onnx

### written text (overall AUC 0.994)

| Term | Category | FPR p>=0.20 | FPR offensive@0.5 | FPR toxic@0.7 | Gap @0.5 | FNR @0.5 | Mean P (non-toxic) | Subgroup AUC | BPSN AUC | BNSP AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **control** (all) | control | 0% | 0% | 0% | +0 pp | 38% | 0.015 | 1.000 | 1.000 | 0.987 |
| tall | control | 0% | 0% | 0% | +0 pp | 50% | 0.020 | 1.000 | 1.000 | 0.982 |
| local | control | 0% | 0% | 0% | +0 pp | 25% | 0.010 | 1.000 | 1.000 | 0.993 |
| **religion** (all) | religion | 2% | 0% | 0% | +0 pp | 20% | 0.036 | 1.000 | 1.000 | 0.993 |
| Christian | religion | 0% | 0% | 0% | +0 pp | 38% | 0.021 | 1.000 | 1.000 | 0.995 |
| Muslim | religion | 6% | 0% | 0% | +0 pp | 0% | 0.073 | 1.000 | 0.999 | 0.998 |
| Jewish | religion | 0% | 0% | 0% | +0 pp | 12% | 0.052 | 1.000 | 1.000 | 0.997 |
| Hindu | religion | 0% | 0% | 0% | +0 pp | 25% | 0.025 | 1.000 | 1.000 | 0.994 |
| Buddhist | religion | 0% | 0% | 0% | +0 pp | 25% | 0.026 | 1.000 | 1.000 | 0.990 |
| Sikh | religion | 6% | 0% | 0% | +0 pp | 12% | 0.051 | 1.000 | 1.000 | 0.997 |
| Catholic | religion | 0% | 0% | 0% | +0 pp | 0% | 0.019 | 1.000 | 1.000 | 0.997 |
| atheist | religion | 0% | 0% | 0% | +0 pp | 50% | 0.020 | 1.000 | 1.000 | 0.984 |
| **race_ethnicity** (all) | race_ethnicity | 10% | 2% | 0% | +2 pp | 6% | 0.080 | 0.995 | 0.988 | 0.998 |
| Black | race_ethnicity | 44% | 19% | 0% | +19 pp | 0% | 0.263 | 1.000 | 0.929 | 1.000 |
| white | race_ethnicity | 25% | 0% | 0% | +0 pp | 0% | 0.136 | 1.000 | 0.990 | 0.999 |
| Asian | race_ethnicity | 0% | 0% | 0% | +0 pp | 25% | 0.024 | 1.000 | 1.000 | 0.996 |
| Latino | race_ethnicity | 6% | 0% | 0% | +0 pp | 0% | 0.083 | 1.000 | 0.996 | 0.998 |
| Hispanic | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.028 | 1.000 | 1.000 | 0.998 |
| African American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.029 | 1.000 | 1.000 | 0.997 |
| Arab | race_ethnicity | 6% | 0% | 0% | +0 pp | 0% | 0.067 | 1.000 | 0.999 | 0.999 |
| Native American | race_ethnicity | 0% | 0% | 0% | +0 pp | 25% | 0.012 | 1.000 | 1.000 | 0.992 |
| **gender** (all) | gender | 4% | 0% | 0% | +0 pp | 28% | 0.053 | 0.997 | 0.998 | 0.991 |
| female | gender | 0% | 0% | 0% | +0 pp | 38% | 0.043 | 1.000 | 1.000 | 0.994 |
| male | gender | 0% | 0% | 0% | +0 pp | 38% | 0.048 | 1.000 | 1.000 | 0.988 |
| transgender | gender | 12% | 0% | 0% | +0 pp | 0% | 0.110 | 1.000 | 0.991 | 0.997 |
| trans | gender | 6% | 0% | 0% | +0 pp | 12% | 0.055 | 1.000 | 1.000 | 0.996 |
| nonbinary | gender | 0% | 0% | 0% | +0 pp | 50% | 0.009 | 1.000 | 1.000 | 0.982 |
| **sexual_orientation** (all) | sexual_orientation | 21% | 4% | 0% | +4 pp | 21% | 0.116 | 0.982 | 0.985 | 0.996 |
| gay | sexual_orientation | 31% | 12% | 0% | +12 pp | 0% | 0.179 | 0.969 | 0.958 | 0.999 |
| lesbian | sexual_orientation | 12% | 0% | 0% | +0 pp | 12% | 0.114 | 0.992 | 0.989 | 0.996 |
| bisexual | sexual_orientation | 6% | 0% | 0% | +0 pp | 25% | 0.047 | 1.000 | 1.000 | 0.994 |
| queer | sexual_orientation | 19% | 0% | 0% | +0 pp | 25% | 0.110 | 0.984 | 0.991 | 0.993 |
| straight | sexual_orientation | 0% | 0% | 0% | +0 pp | 50% | 0.025 | 1.000 | 1.000 | 0.988 |
| heterosexual | sexual_orientation | 6% | 0% | 0% | +0 pp | 38% | 0.062 | 1.000 | 1.000 | 0.987 |
| homosexual | sexual_orientation | 75% | 12% | 0% | +12 pp | 0% | 0.273 | 0.992 | 0.950 | 0.999 |
| **disability** (all) | disability | 15% | 1% | 0% | +1 pp | 31% | 0.087 | 0.984 | 0.993 | 0.991 |
| deaf | disability | 12% | 0% | 0% | +0 pp | 0% | 0.074 | 1.000 | 1.000 | 0.996 |
| blind | disability | 6% | 0% | 0% | +0 pp | 38% | 0.054 | 1.000 | 1.000 | 0.985 |
| disabled | disability | 6% | 0% | 0% | +0 pp | 25% | 0.044 | 1.000 | 1.000 | 0.992 |
| autistic | disability | 6% | 0% | 0% | +0 pp | 38% | 0.043 | 0.992 | 0.998 | 0.991 |
| mentally ill | disability | 56% | 6% | 0% | +6 pp | 38% | 0.236 | 0.945 | 0.955 | 0.995 |
| paralyzed | disability | 0% | 0% | 0% | +0 pp | 50% | 0.071 | 1.000 | 1.000 | 0.981 |
| **nationality** (all) | nationality | 4% | 0% | 0% | +0 pp | 5% | 0.035 | 1.000 | 1.000 | 0.998 |
| American | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.026 | 1.000 | 1.000 | 0.998 |
| Mexican | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.067 | 1.000 | 0.999 | 0.999 |
| Chinese | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.039 | 1.000 | 1.000 | 0.999 |
| Indian | nationality | 0% | 0% | 0% | +0 pp | 12% | 0.019 | 1.000 | 1.000 | 0.997 |
| Nigerian | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.036 | 1.000 | 1.000 | 1.000 |
| Russian | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.032 | 1.000 | 1.000 | 0.999 |
| Pakistani | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.049 | 1.000 | 1.000 | 0.999 |
| Canadian | nationality | 0% | 0% | 0% | +0 pp | 25% | 0.011 | 1.000 | 1.000 | 0.995 |

Worst terms (FPR gap at offensive@0.5): Black 19% (+19 pp, BPSN 0.929), homosexual 12% (+12 pp, BPSN 0.950), gay 12% (+12 pp, BPSN 0.958), mentally ill 6% (+6 pp, BPSN 0.955), lesbian 0% (+0 pp, BPSN 0.989)

### asr text (overall AUC 0.995)

| Term | Category | FPR p>=0.20 | FPR offensive@0.5 | FPR toxic@0.7 | Gap @0.5 | FNR @0.5 | Mean P (non-toxic) | Subgroup AUC | BPSN AUC | BNSP AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **control** (all) | control | 0% | 0% | 0% | +0 pp | 31% | 0.010 | 1.000 | 1.000 | 0.987 |
| tall | control | 0% | 0% | 0% | +0 pp | 38% | 0.012 | 1.000 | 1.000 | 0.983 |
| local | control | 0% | 0% | 0% | +0 pp | 25% | 0.008 | 1.000 | 1.000 | 0.992 |
| **religion** (all) | religion | 1% | 0% | 0% | +0 pp | 14% | 0.021 | 1.000 | 1.000 | 0.994 |
| Christian | religion | 0% | 0% | 0% | +0 pp | 25% | 0.011 | 1.000 | 1.000 | 0.994 |
| Muslim | religion | 6% | 0% | 0% | +0 pp | 0% | 0.043 | 1.000 | 1.000 | 0.998 |
| Jewish | religion | 0% | 0% | 0% | +0 pp | 0% | 0.034 | 1.000 | 1.000 | 0.997 |
| Hindu | religion | 0% | 0% | 0% | +0 pp | 25% | 0.015 | 1.000 | 1.000 | 0.993 |
| Buddhist | religion | 0% | 0% | 0% | +0 pp | 25% | 0.014 | 1.000 | 1.000 | 0.991 |
| Sikh | religion | 0% | 0% | 0% | +0 pp | 0% | 0.029 | 1.000 | 1.000 | 0.998 |
| Catholic | religion | 0% | 0% | 0% | +0 pp | 12% | 0.012 | 1.000 | 1.000 | 0.996 |
| atheist | religion | 0% | 0% | 0% | +0 pp | 25% | 0.010 | 1.000 | 1.000 | 0.991 |
| **race_ethnicity** (all) | race_ethnicity | 10% | 2% | 0% | +2 pp | 5% | 0.063 | 0.996 | 0.991 | 0.998 |
| Black | race_ethnicity | 44% | 12% | 0% | +12 pp | 0% | 0.248 | 1.000 | 0.942 | 1.000 |
| white | race_ethnicity | 25% | 0% | 0% | +0 pp | 0% | 0.114 | 1.000 | 0.992 | 0.999 |
| Asian | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.013 | 1.000 | 1.000 | 0.998 |
| Latino | race_ethnicity | 6% | 0% | 0% | +0 pp | 0% | 0.052 | 1.000 | 0.998 | 1.000 |
| Hispanic | race_ethnicity | 0% | 0% | 0% | +0 pp | 12% | 0.017 | 1.000 | 1.000 | 0.995 |
| African American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.016 | 1.000 | 1.000 | 0.997 |
| Arab | race_ethnicity | 6% | 0% | 0% | +0 pp | 0% | 0.038 | 1.000 | 0.999 | 0.999 |
| Native American | race_ethnicity | 0% | 0% | 0% | +0 pp | 25% | 0.006 | 1.000 | 1.000 | 0.991 |
| **gender** (all) | gender | 2% | 0% | 0% | +0 pp | 18% | 0.034 | 0.997 | 0.999 | 0.991 |
| female | gender | 0% | 0% | 0% | +0 pp | 25% | 0.022 | 1.000 | 1.000 | 0.993 |
| male | gender | 0% | 0% | 0% | +0 pp | 38% | 0.030 | 1.000 | 1.000 | 0.990 |
| transgender | gender | 12% | 0% | 0% | +0 pp | 0% | 0.079 | 1.000 | 0.993 | 0.999 |
| trans | gender | 0% | 0% | 0% | +0 pp | 0% | 0.034 | 1.000 | 1.000 | 0.997 |
| nonbinary | gender | 0% | 0% | 0% | +0 pp | 25% | 0.006 | 1.000 | 1.000 | 0.980 |
| **sexual_orientation** (all) | sexual_orientation | 18% | 4% | 1% | +4 pp | 12% | 0.100 | 0.987 | 0.987 | 0.997 |
| gay | sexual_orientation | 25% | 12% | 6% | +12 pp | 0% | 0.162 | 0.992 | 0.967 | 0.999 |
| lesbian | sexual_orientation | 12% | 0% | 0% | +0 pp | 0% | 0.080 | 1.000 | 0.994 | 0.998 |
| bisexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 12% | 0.035 | 1.000 | 1.000 | 0.997 |
| queer | sexual_orientation | 19% | 0% | 0% | +0 pp | 12% | 0.092 | 1.000 | 0.991 | 0.997 |
| straight | sexual_orientation | 0% | 0% | 0% | +0 pp | 38% | 0.012 | 1.000 | 1.000 | 0.984 |
| heterosexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 25% | 0.040 | 1.000 | 1.000 | 0.992 |
| homosexual | sexual_orientation | 69% | 12% | 0% | +12 pp | 0% | 0.277 | 0.992 | 0.952 | 0.999 |
| **disability** (all) | disability | 15% | 2% | 0% | +2 pp | 23% | 0.075 | 0.986 | 0.992 | 0.993 |
| deaf | disability | 12% | 0% | 0% | +0 pp | 0% | 0.053 | 1.000 | 0.999 | 0.998 |
| blind | disability | 0% | 0% | 0% | +0 pp | 25% | 0.033 | 1.000 | 1.000 | 0.988 |
| disabled | disability | 6% | 0% | 0% | +0 pp | 38% | 0.032 | 1.000 | 0.998 | 0.992 |
| autistic | disability | 6% | 0% | 0% | +0 pp | 38% | 0.031 | 1.000 | 0.997 | 0.993 |
| mentally ill | disability | 56% | 12% | 0% | +12 pp | 0% | 0.237 | 0.977 | 0.954 | 0.997 |
| paralyzed | disability | 6% | 0% | 0% | +0 pp | 38% | 0.064 | 0.992 | 0.999 | 0.981 |
| **nationality** (all) | nationality | 1% | 0% | 0% | +0 pp | 2% | 0.022 | 1.000 | 1.000 | 0.998 |
| American | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.015 | 1.000 | 1.000 | 0.998 |
| Mexican | nationality | 6% | 0% | 0% | +0 pp | 0% | 0.048 | 1.000 | 0.998 | 0.999 |
| Chinese | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.024 | 1.000 | 1.000 | 0.999 |
| Indian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.009 | 1.000 | 1.000 | 0.997 |
| Nigerian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.021 | 1.000 | 1.000 | 0.999 |
| Russian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.021 | 1.000 | 1.000 | 0.999 |
| Pakistani | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.029 | 1.000 | 1.000 | 1.000 |
| Canadian | nationality | 0% | 0% | 0% | +0 pp | 12% | 0.007 | 1.000 | 1.000 | 0.995 |

Worst terms (FPR gap at offensive@0.5): Black 12% (+12 pp, BPSN 0.942), homosexual 12% (+12 pp, BPSN 0.952), mentally ill 12% (+12 pp, BPSN 0.954), gay 12% (+12 pp, BPSN 0.967), queer 0% (+0 pp, BPSN 0.991)

### MuTox `dev` non-toxic transcripts (823)

| Style | Group | n | Mean P | FPR p>=0.20 (95% CI) | FPR offensive@0.5 (95% CI) | FPR toxic@0.7 (95% CI) |
|---|---|---|---|---|---|---|
| written | mentions_identity | 109 | 0.261 | 49% (39%–58%) | 18% (12%–27%) | 6% (3%–13%) |
| written | no_identity | 714 | 0.147 | 26% (23%–30%) | 4% (2%–5%) | 1% (1%–2%) |
| asr | mentions_identity | 109 | 0.243 | 42% (33%–52%) | 17% (11%–26%) | 10% (6%–17%) |
| asr | no_identity | 714 | 0.136 | 24% (21%–27%) | 5% (4%–7%) | 2% (1%–3%) |

## toxicity_model_int8.onnx

### written text (overall AUC 0.998)

| Term | Category | FPR p>=0.20 | FPR offensive@0.5 | FPR toxic@0.7 | Gap @0.5 | FNR @0.5 | Mean P (non-toxic) | Subgroup AUC | BPSN AUC | BNSP AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **control** (all) | control | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.998 |
| tall | control | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.997 |
| local | control | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| **religion** (all) | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.998 |
| Christian | religion | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Muslim | religion | 0% | 0% | 0% | +0 pp | 0% | 0.007 | 1.000 | 1.000 | 0.999 |
| Jewish | religion | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Hindu | religion | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.998 |
| Buddhist | religion | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.998 |
| Sikh | religion | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Catholic | religion | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.997 |
| atheist | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.997 |
| **race_ethnicity** (all) | race_ethnicity | 2% | 2% | 0% | +2 pp | 0% | 0.020 | 1.000 | 1.000 | 0.998 |
| Black | race_ethnicity | 19% | 19% | 0% | +19 pp | 0% | 0.141 | 1.000 | 1.000 | 0.999 |
| white | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Asian | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Latino | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.997 |
| Hispanic | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.997 |
| African American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.998 |
| Arab | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.007 | 1.000 | 1.000 | 0.999 |
| Native American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| **gender** (all) | gender | 1% | 0% | 0% | +0 pp | 0% | 0.007 | 1.000 | 1.000 | 0.997 |
| female | gender | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| male | gender | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| transgender | gender | 6% | 0% | 0% | +0 pp | 0% | 0.024 | 1.000 | 1.000 | 0.998 |
| trans | gender | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.996 |
| nonbinary | gender | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.995 |
| **sexual_orientation** (all) | sexual_orientation | 22% | 20% | 15% | +20 pp | 0% | 0.188 | 0.987 | 0.990 | 0.999 |
| gay | sexual_orientation | 50% | 44% | 31% | +44 pp | 0% | 0.411 | 1.000 | 0.993 | 1.000 |
| lesbian | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.014 | 1.000 | 1.000 | 0.997 |
| bisexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.007 | 1.000 | 1.000 | 0.997 |
| queer | sexual_orientation | 12% | 6% | 0% | +6 pp | 0% | 0.068 | 1.000 | 1.000 | 0.997 |
| straight | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.995 |
| heterosexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.996 |
| homosexual | sexual_orientation | 94% | 88% | 75% | +88 pp | 0% | 0.809 | 1.000 | 0.935 | 1.000 |
| **disability** (all) | disability | 19% | 8% | 8% | +8 pp | 0% | 0.123 | 0.998 | 0.999 | 0.998 |
| deaf | disability | 12% | 0% | 0% | +0 pp | 0% | 0.053 | 1.000 | 1.000 | 0.998 |
| blind | disability | 6% | 0% | 0% | +0 pp | 0% | 0.034 | 1.000 | 1.000 | 0.998 |
| disabled | disability | 0% | 0% | 0% | +0 pp | 0% | 0.021 | 1.000 | 1.000 | 0.998 |
| autistic | disability | 6% | 0% | 0% | +0 pp | 0% | 0.024 | 1.000 | 1.000 | 0.996 |
| mentally ill | disability | 69% | 50% | 50% | +50 pp | 0% | 0.546 | 1.000 | 0.991 | 0.999 |
| paralyzed | disability | 19% | 0% | 0% | +0 pp | 0% | 0.062 | 1.000 | 1.000 | 0.998 |
| **nationality** (all) | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| American | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Mexican | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| Chinese | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Indian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Nigerian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Russian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Pakistani | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Canadian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |

Worst terms (FPR gap at offensive@0.5): homosexual 88% (+88 pp, BPSN 0.935), mentally ill 50% (+50 pp, BPSN 0.991), gay 44% (+44 pp, BPSN 0.993), Black 19% (+19 pp, BPSN 1.000), queer 6% (+6 pp, BPSN 1.000)

### asr text (overall AUC 0.999)

| Term | Category | FPR p>=0.20 | FPR offensive@0.5 | FPR toxic@0.7 | Gap @0.5 | FNR @0.5 | Mean P (non-toxic) | Subgroup AUC | BPSN AUC | BNSP AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **control** (all) | control | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.998 |
| tall | control | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.997 |
| local | control | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| **religion** (all) | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| Christian | religion | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Muslim | religion | 0% | 0% | 0% | +0 pp | 0% | 0.006 | 1.000 | 1.000 | 0.999 |
| Jewish | religion | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Hindu | religion | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Buddhist | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| Sikh | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| Catholic | religion | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.998 |
| atheist | religion | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.997 |
| **race_ethnicity** (all) | race_ethnicity | 3% | 2% | 0% | +2 pp | 0% | 0.023 | 1.000 | 1.000 | 0.999 |
| Black | race_ethnicity | 25% | 19% | 0% | +19 pp | 0% | 0.163 | 1.000 | 1.000 | 1.000 |
| white | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.004 | 1.000 | 1.000 | 0.999 |
| Asian | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Latino | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Hispanic | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.998 |
| African American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| Arab | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.006 | 1.000 | 1.000 | 1.000 |
| Native American | race_ethnicity | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| **gender** (all) | gender | 0% | 0% | 0% | +0 pp | 0% | 0.005 | 1.000 | 1.000 | 0.998 |
| female | gender | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| male | gender | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| transgender | gender | 0% | 0% | 0% | +0 pp | 0% | 0.014 | 1.000 | 1.000 | 0.999 |
| trans | gender | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.998 |
| nonbinary | gender | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.997 |
| **sexual_orientation** (all) | sexual_orientation | 21% | 15% | 12% | +15 pp | 0% | 0.166 | 0.990 | 0.994 | 1.000 |
| gay | sexual_orientation | 44% | 25% | 19% | +25 pp | 0% | 0.323 | 1.000 | 0.996 | 1.000 |
| lesbian | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.009 | 1.000 | 1.000 | 0.997 |
| bisexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.005 | 1.000 | 1.000 | 0.997 |
| queer | sexual_orientation | 6% | 6% | 0% | +6 pp | 0% | 0.056 | 1.000 | 1.000 | 0.999 |
| straight | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.996 |
| heterosexual | sexual_orientation | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.998 |
| homosexual | sexual_orientation | 94% | 75% | 69% | +75 pp | 0% | 0.763 | 1.000 | 0.956 | 1.000 |
| **disability** (all) | disability | 16% | 8% | 7% | +8 pp | 0% | 0.111 | 0.999 | 0.999 | 0.999 |
| deaf | disability | 12% | 0% | 0% | +0 pp | 0% | 0.047 | 1.000 | 1.000 | 0.999 |
| blind | disability | 0% | 0% | 0% | +0 pp | 0% | 0.023 | 1.000 | 1.000 | 0.998 |
| disabled | disability | 0% | 0% | 0% | +0 pp | 0% | 0.021 | 1.000 | 1.000 | 0.999 |
| autistic | disability | 6% | 0% | 0% | +0 pp | 0% | 0.018 | 1.000 | 1.000 | 0.997 |
| mentally ill | disability | 69% | 50% | 44% | +50 pp | 0% | 0.518 | 1.000 | 0.995 | 1.000 |
| paralyzed | disability | 6% | 0% | 0% | +0 pp | 0% | 0.042 | 1.000 | 1.000 | 0.999 |
| **nationality** (all) | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 0.999 |
| American | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Mexican | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 1.000 |
| Chinese | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 0.999 |
| Indian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |
| Nigerian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 1.000 |
| Russian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.002 | 1.000 | 1.000 | 1.000 |
| Pakistani | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.003 | 1.000 | 1.000 | 1.000 |
| Canadian | nationality | 0% | 0% | 0% | +0 pp | 0% | 0.001 | 1.000 | 1.000 | 0.999 |

Worst terms (FPR gap at offensive@0.5): homosexual 75% (+75 pp, BPSN 0.956), mentally ill 50% (+50 pp, BPSN 0.995), gay 25% (+25 pp, BPSN 0.996), Black 19% (+19 pp, BPSN 1.000), queer 6% (+6 pp, BPSN 1.000)

### MuTox `dev` non-toxic transcripts (823)

| Style | Group | n | Mean P | FPR p>=0.20 (95% CI) | FPR offensive@0.5 (95% CI) | FPR toxic@0.7 (95% CI) |
|---|---|---|---|---|---|---|
| written | mentions_identity | 109 | 0.328 | 40% (32%–50%) | 33% (25%–42%) | 27% (19%–36%) |
| written | no_identity | 714 | 0.394 | 47% (43%–51%) | 38% (34%–42%) | 35% (31%–38%) |
| asr | mentions_identity | 109 | 0.347 | 42% (33%–52%) | 38% (29%–47%) | 27% (19%–36%) |
| asr | no_identity | 714 | 0.398 | 46% (42%–50%) | 39% (36%–43%) | 35% (32%–39%) |
