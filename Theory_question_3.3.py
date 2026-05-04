import pandas as pd
import numpy as np

def solve_most_probable_word(k):
    if k <= 0:
        return "", 0
    if k == 1:
        
        return "B", 0.325

    states = ["B", "K", "O"]

    P = pd.DataFrame(
        data=[
            [0.1, 0.4, 0.2],  
            [0.325, 0.0, 0.2],
            [0.25, 0.4, 0.2]  
        ],
        index=states,
        columns=states
    )
    
    end_probs = {"B": 0.325, "K": 0.2, "O": 0.4}
    
    dp = {t: {s: 0.0 for s in states} for t in range(1, k + 1)}
    
    path = {t: {s: None for s in states} for t in range(2, k + 1)}
    
    dp[1]["B"] = 1.0
    
    for t in range(2, k + 1):
        for curr in states:
            options = {}
            for prev in states:
                prob = dp[t-1][prev] * P[prev][curr]
                options[prev] = prob
            
            best_prev = max(options, key=options.get)
            dp[t][curr] = options[best_prev]
            path[t][curr] = best_prev
            
    final_scores = {s: dp[k][s] * end_probs[s] for s in states}
    best_final_state = max(final_scores, key=final_scores.get)
    max_probability = final_scores[best_final_state]
    
    word = []
    current_s = best_final_state
    for t in range(k, 1, -1):
        word.append(current_s)
        current_s = path[t][current_s]
    
    word.append("B") 
    
    final_word = "".join(word[::-1])
    
    return final_word, max_probability

if __name__ == "__main__":
    K_VALUE = 5
    result_word, prob = solve_most_probable_word(K_VALUE)
    
    print(f"word of size {K_VALUE} ---")
    print(f"the most probable word: {result_word}")
    print(f"total probability: {prob:.10f}")
            
        