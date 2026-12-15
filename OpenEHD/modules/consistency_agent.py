class ConsistencyAgent:
    def check(self, contrastive, fact, logic):
        if fact.get('status') != 'ok' or logic.get('status') != 'ok':
            return {'status': 'unavailable', 'agreement': None}
        a, b = fact.get('verdict'), logic.get('verdict')
        if 'uncertain' in (a, b):
            return {'status': 'uncertain', 'agreement': None}
        return {'status': 'consistent' if a == b else 'disagreement', 'agreement': a == b,
                'meaning': 'Cross-agent label agreement; not repeated-sampling confidence'}
