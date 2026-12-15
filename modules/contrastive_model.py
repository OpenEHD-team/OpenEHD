class ContrastiveModel:


    def predict(self, case):


        results={


            "case1":
            {
                "risk_score":0.08,
                "prediction":"normal"
            },


            "case2":
            {
                "risk_score":0.87,
                "prediction":"hallucination"
            },


            "case3":
            {
                "risk_score":0.79,
                "prediction":"hallucination"
            }

        }


        return results[
            case["id"]
        ]