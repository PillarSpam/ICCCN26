import numpy as np
import matplotlib.pyplot as plt


def get_moving_average(rewards):
    window = 20
    moving_avg = [
        np.mean(rewards[max(0, i-window):i+1])
        for i in range(len(rewards))
    ]
    return moving_avg


def compute_distance(a, b):
    return abs(a - b)


def compute_completion_time(tasks, compute_power, distance, rs):
    return (1 - rs) * ((tasks + 1) / compute_power) + 1 * distance


def bandit_reward(action, node_tasks, compute_power, start_node, rs):
    distance = compute_distance(start_node, action)
    cost = compute_completion_time(
        node_tasks[action],
        compute_power[action],
        distance,
        rs
    )
    reward = -cost 
    return reward, cost 


def epsilon_greedy_bandit(num_nodes, num_rounds, e, l_r):
    computational_abilties = [np.random.randint(1, 10) for i in range(num_nodes)]
    computational_abilties = np.array(computational_abilties)
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    q_values = np.zeros(num_nodes)
    task_lst = np.random.uniform(0, 10, num_nodes)
    costs = []


    for i in range(num_rounds):

        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = task_lst[task_ind] + np.random.choice([1, -1])
            else:
                continue
        if i % 100 == 0 and len(computational_abilties) > 1:

            if np.random.random() < 0.5:
                q_values = np.append(q_values, 0)
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                task_lst = np.append(
                    task_lst,
                    np.random.uniform(0, 10)
                )
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))

            else:
                ind = np.random.randint(len(computational_abilties))

                q_values = np.delete(q_values, ind)
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                reliability_scores = np.delete(reliability_scores, ind)

       
        start_node = np.random.randint(len(computational_abilties))

        if np.random.random() < e:
            action = np.random.randint(len(computational_abilties))
        else:
            action = np.argmax(q_values)

        reward, cost = bandit_reward(
            action, task_lst, computational_abilties, start_node, reliability_scores[action]
        )

        costs.append(cost)

        q_values[action] += l_r * (reward - q_values[action])

    m_a = get_moving_average(costs)
    return m_a
    #graph_rewards(m_a, n)

def ucb_bandit(num_nodes, num_rounds, alpha, l_r):
    computational_abilties = [np.random.randint(1, 10) for i in range(num_nodes)]
    computational_abilties = np.array(computational_abilties)
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    q_values = np.zeros(num_nodes)
    task_lst = np.random.uniform(0, 10, num_nodes)
    costs = []
    action_counts = [0 for i in range(len(computational_abilties))]

    for i in range(num_rounds):

        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = task_lst[task_ind] + np.random.choice([1, -1])
            else:
                continue
        if i % 100 == 0 and len(computational_abilties) > 1:
            
            if np.random.random() < 0.5:
                q_values = np.append(q_values, 0)
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                task_lst = np.append(
                    task_lst,
                    np.random.uniform(0, 10)
                )
                action_counts.append(0)
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))

            else:
                ind = np.random.randint(len(computational_abilties))

                q_values = np.delete(q_values, ind)
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                action_counts.pop(ind)
                reliability_scores = np.delete(reliability_scores, ind)

        start_node = np.random.randint(len(computational_abilties))

    
        num_actions = len(computational_abilties)
        ucb_values = np.zeros(num_actions)

        for a in range(num_actions):
            if action_counts[a] == 0:
                action = a
                break
            

            ucb_values[a] = q_values[a] + alpha * np.sqrt(np.log(i + 1) / action_counts[a])
        else:
            action = np.argmax(ucb_values)
        
        action_counts[action] += 1
        reward, cost = bandit_reward(
            action, task_lst, computational_abilties, start_node, reliability_scores[action]
        )

        costs.append(cost)

        q_values[action] += l_r * (reward - q_values[action])

    m_a = get_moving_average(costs)
    return m_a



def linucb_contextual(num_nodes, num_rounds, alpha):
    computational_abilties = [np.random.randint(1, 10) for i in range(num_nodes)]
    computational_abilties = np.array(computational_abilties)
    costs = []
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    d = 4 
    A = [np.identity(d) for _ in range(len(computational_abilties))]
    b = [np.zeros(d) for _ in range(len(computational_abilties))]
    task_lst = np.random.uniform(0, 10, num_nodes)
    for t in range(num_rounds):
        
        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = task_lst[task_ind] + np.random.choice([1, -1])
            else:
                continue
        
        if t % 100 == 0 and len(computational_abilties) > 1:
            if np.random.random() < 0.5:
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                A.append(np.identity(d))
                b.append(np.zeros(d))
                task_lst = np.append(
                    task_lst,
                    np.random.uniform(0, 10)
                )
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))

            else:
                ind = np.random.randint(len(computational_abilties))
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                A.pop(ind)
                b.pop(ind)
                reliability_scores = np.delete(reliability_scores, ind)
        
        start_node = np.random.randint(len(computational_abilties))

    

        ucb_scores = []
        feature_vectors = []

        for node in range(len(computational_abilties)):
            distance = compute_distance(start_node, node)

            x = np.array([
                task_lst[node],
                computational_abilties[node],
                distance,
                reliability_scores[node]
            ])
            A_inv = np.linalg.inv(A[node])
            theta = A_inv @ b[node]
            feature_vectors.append(x)

            mean = theta.T @ x
            confidence = alpha * np.sqrt(x.T @ A_inv @ x)

            ucb_scores.append(mean + confidence)

        chosen = np.argmax(ucb_scores)
        x_chosen = feature_vectors[chosen]

        reward, cost = bandit_reward(
            chosen, task_lst, computational_abilties, start_node, reliability_scores[chosen]
        )

        costs.append(cost)

        

    
        A[chosen] += np.outer(x_chosen, x_chosen.T)
        b[chosen] += reward * x_chosen
    m_a = get_moving_average(costs)
    return m_a
    


def epsilon_greedy_contextual(num_nodes, num_rounds, e):
    computational_abilties = [np.random.randint(1, 10) for i in range(num_nodes)]
    computational_abilties = np.array(computational_abilties)
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    costs = []
    d = 4  
    A = [np.identity(d) for i in range(len(computational_abilties))]
    b = [np.zeros(d) for i in range(len(computational_abilties))]
    task_lst = np.random.uniform(0, 10, num_nodes)
    for t in range(num_rounds):
        
        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = task_lst[task_ind] + np.random.choice([1, -1])
            else:
                continue
        
        if t % 100 == 0 and len(computational_abilties) > 1:
            if np.random.random() < 0.5:
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                task_lst = np.append(
                    task_lst,
                    np.random.uniform(0, 10)
                )
                A.append(np.identity(d))
                b.append(np.zeros(d))
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))

            else:
                ind = np.random.randint(len(computational_abilties))
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                A.pop(ind)
                b.pop(ind)
                reliability_scores = np.delete(reliability_scores, ind)
        
        start_node = np.random.randint(len(computational_abilties))

        feature_vectors = []

        for node in range(len(computational_abilties)):
            distance = compute_distance(start_node, node)

            x = np.array([
                task_lst[node],
                computational_abilties[node],
                distance,
                reliability_scores[node]
            ])

            feature_vectors.append(x)

        if np.random.random() < e:
            action = np.random.randint(len(computational_abilties))

        else:
            predictions = []
            for a in range(len(computational_abilties)):
                
                A_inv = np.linalg.inv(A[a])
                theta = A_inv @ b[a]

                pred = theta.T @ feature_vectors[a]
                predictions.append(pred)

            action = np.argmax(predictions)



        reward, cost = bandit_reward(
            action, task_lst, computational_abilties, start_node, reliability_scores[action]
        )

        costs.append(cost)

        m = feature_vectors[action]
        A[action] += np.outer(m, m)
        b[action] += reward * m
    m_a = get_moving_average(costs)
    return m_a


def random(num_nodes, num_rounds):
    computational_abilties = np.array([np.random.randint(1, 10) for i in range(num_nodes)])
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    task_lst = np.random.uniform(0, 10, num_nodes)
    costs = []
 
    for i in range(num_rounds):
 
        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = max(1, task_lst[task_ind] + np.random.choice([1, -1]))
            else:
                continue
 
        if i % 100 == 0 and len(computational_abilties) > 1:
            if np.random.random() < 0.5:
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                task_lst = np.append(task_lst, np.random.uniform(0, 10))
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))
            else:
                ind = np.random.randint(len(computational_abilties))
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                reliability_scores = np.delete(reliability_scores, ind)
 
        start_node = np.random.randint(len(computational_abilties))
 
        action = np.random.randint(len(computational_abilties))
 
        _, cost = bandit_reward(
            action, task_lst, computational_abilties, start_node, reliability_scores[action]
        )
        costs.append(cost)
 
    return get_moving_average(costs)


def greedy(num_nodes, num_rounds):
    computational_abilties = np.array([np.random.randint(1, 10) for i in range(num_nodes)])
    reliability_scores = np.random.uniform(0.4, 1.0, size=num_nodes)
    task_lst = np.random.uniform(0, 10, num_nodes)
    costs = []
 
    for i in range(num_rounds):
 
        for task_ind in range(len(task_lst)):
            if task_lst[task_ind] > 0:
                task_lst[task_ind] = max(1, task_lst[task_ind] + np.random.choice([1, -1]))
            else:
                continue
 
        if i % 100 == 0 and len(computational_abilties) > 1:
            if np.random.random() < 0.5:
                computational_abilties = np.append(computational_abilties, np.random.randint(1, 10))
                task_lst = np.append(task_lst, np.random.uniform(0, 10))
                reliability_scores = np.append(reliability_scores, np.random.uniform(0.4, 1.0))
            else:
                ind = np.random.randint(len(computational_abilties))
                computational_abilties = np.delete(computational_abilties, ind)
                task_lst = np.delete(task_lst, ind)
                reliability_scores = np.delete(reliability_scores, ind)
 
        start_node = np.random.randint(len(computational_abilties))
        
        if start_node + 1 < len(computational_abilties):
            action = start_node + 1
        else:
            action = start_node - 1
 
        _, cost = bandit_reward(
            action, task_lst, computational_abilties, start_node, reliability_scores[action]
        )
        costs.append(cost)
 
    return get_moving_average(costs)




def run_simulation_1(num_bandits, num_nodes, num_rounds, e, l_r):
    all_rewards = []

    for _ in range(num_bandits):
        rewards = epsilon_greedy_bandit(num_nodes, num_rounds, e, l_r)
        all_rewards.append(rewards)

    avg_rewards = np.mean(all_rewards, axis=0)

    m_a = get_moving_average(avg_rewards)
    return m_a

def run_simulation_2(num_bandits, num_nodes, num_rounds, alpha):
    all_rewards = []

    for _ in range(num_bandits):
        rewards = linucb_contextual(num_nodes, num_rounds, alpha)
        all_rewards.append(rewards)

    avg_rewards = np.mean(all_rewards, axis=0)

    m_a = get_moving_average(avg_rewards)
    return m_a

def run_simulation_3(num_bandits, num_nodes, num_rounds, alpha, l_r):
    all_rewards = []

    for _ in range(num_bandits):
        rewards = ucb_bandit(num_nodes, num_rounds, alpha, l_r)
        all_rewards.append(rewards)

    avg_rewards = np.mean(all_rewards, axis=0)

    m_a = get_moving_average(avg_rewards)
    return m_a

def run_simulation_4(num_bandits, num_nodes, num_rounds, e):
    all_rewards = []

    for _ in range(num_bandits):
        rewards = epsilon_greedy_contextual(num_nodes, num_rounds, e)
        all_rewards.append(rewards)

    avg_rewards = np.mean(all_rewards, axis=0)

    m_a = get_moving_average(avg_rewards)
    return m_a

def run_simulation_5(num_bandits, num_nodes, num_rounds, l_r):
    all_costs = []
    for _ in range(num_bandits):
        costs = random(num_nodes, num_rounds)
        all_costs.append(costs)
    return get_moving_average(np.mean(all_costs, axis=0))

def run_simulation_6(num_bandits, num_nodes, num_rounds, l_r):
    all_costs = []
    for _ in range(num_bandits):
        costs = greedy(num_nodes, num_rounds)
        all_costs.append(costs)
    return get_moving_average(np.mean(all_costs, axis=0))



def graph_rewards(rewards, num_runs, num_nodes, ind):
    x = [i + 1 for i in range(num_runs)]
    plt.figure()
    plt.plot(x, rewards[0], label="ep_norm")
    plt.plot(x, rewards[1], label="context_UCB")
    plt.plot(x, rewards[2], label="UCB_norm")
    plt.plot(x, rewards[3], label="context_ep")
    plt.plot(x, rewards[4], label="random")
    plt.plot(x, rewards[5], label="greedy")
    plt.legend(loc="upper right")
    plt.xlabel("Rounds")
    plt.ylabel("Completion Time")
    plt.title("N={}".format(num_nodes))
    plt.savefig("g{}.png".format(ind))
    plt.savefig("g{}.eps".format(ind), format="eps")



num_rounds = 1000



alpha = 0.1
for i in range(1, 5):
    num_nodes = 10 ** i    
    y1 = run_simulation_1(2, num_nodes, num_rounds, 0.1, 0.1)
    y2 = run_simulation_2(2, num_nodes, num_rounds, alpha)
    y3 = run_simulation_3(2, num_nodes, num_rounds,alpha, 0.1)
    y4 = run_simulation_4(2, num_nodes, num_rounds, 0.1)
    y5 = run_simulation_5(2, num_nodes, num_rounds, 0.1)
    y6 = run_simulation_5(2, num_nodes, num_rounds, 0.1)
    graph_rewards([y1, y2, y3, y4, y5, y6], num_rounds, num_nodes, i)