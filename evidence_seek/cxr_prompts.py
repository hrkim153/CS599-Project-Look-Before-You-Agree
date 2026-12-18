FIVE_FINDINGS = ['atelectasis', 'cardiomegaly', 'consolidation', 'edema', 'pleural_effusion']
# MedGemma technical report Table A4: https://arxiv.org/html/2507.05201v3#A2.T4
# Each phrase is encoded separately; groups are ordered Absent, Present.
A4_PROMPT_GROUPS = {
    "atelectasis": [["no atelectasis", "no acute cardiopulmonary process"],
        ["adjacent atelectasis", "bibasilar atelectasis", "there is atelectasis"]],
    "cardiomegaly": [["heart size is normal", "cardiac size is within normal limits",
        "cardiothoracic ratio within normal limits", "no acute cardiopulmonary process",
        "normal study", "no evidence of cardiomegaly"],
        ["mild cardiomegaly", "moderate cardiomegaly", "severe cardiomegaly", "enlarged cardiac silhouette"]],
    "consolidation": [["no focal consolidation", "no acute cardiopulmonary process", "normal study"],
        ["alveolar consolidation", "densely consolidated lobe", "consolidation",
         "airspace consolidation", "bibasilar consolidations", "suggestive of consolidation"]],
    "edema": [["no pulmonary edema", "no acute cardiopulmonary process", "normal study"],
        ["mild pulmonary edema", "moderate pulmonary edema", "severe pulmonary edema"]],
    "pleural_effusion": [["no evidence of pleural effusion", "no acute cardiopulmonary process", "normal study"],
        ["left pleural effusion", "right pleural effusion", "bilateral pleural effusions"]],
}


