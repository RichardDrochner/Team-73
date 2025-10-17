from luxai_s3.wrappers import LuxAIS3GymEnv, RecordEpisode
import agents
import glob, os, json

# Function to inject player names into replay JSON metadata
def inject_names(path, name_p0, name_p1):
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    md = j.setdefault("metadata", {})
    players = md.setdefault("players", {})
    players["player_0"] = name_p0
    players["player_1"] = name_p1
    with open(path, "w", encoding="utf-8") as f:
        json.dump(j, f)

# Main function to run two agents against each other
def run_agents(player_0, player_1, replay_save_dir, games_to_play=10, train=True, save_frequency=10):

    # If replay_save_dir does not exist, create it
    if not os.path.exists(replay_save_dir):
        os.makedirs(replay_save_dir)

    # Set up Lux AI environment with recording wrapper
    env = RecordEpisode(
        LuxAIS3GymEnv(numpy_output=True), save_on_close=True, save_on_reset=True, save_dir=replay_save_dir
    )

    # Set agents to eval mode if not training (e.g. set epsilon to 0 for epsilon-greedy policies, turn off dropout, etc.).
    # Requires agent to implement set_to_eval_mode() method.
    if not train:
        for agent in [player_0, player_1]:
            if hasattr(agent, "set_to_eval_mode"):
                agent.set_to_eval_mode()

    # Main loop to play multiple games
    for i in range(games_to_play):

        # Reset environment and get initial observations
        obs, info = env.reset()

        # Provide environment configuration to agents.
        # Only contains observable game parameters such as map size, max number of steps, etc.
        env_cfg = info["params"]
        player_0.set_env_cfg(env_cfg)
        player_1.set_env_cfg(env_cfg)

        # Save trained agent every n-th game.
        # Requires agent to implement save_agent() method.
        if train and i % save_frequency == 0:
            for agent in [player_0, player_1]:
                if hasattr(agent, "save_agent"):
                    agent.save_agent()

        # Main game loop
        game_done = False
        step = 0
        print(f"Running game {i}")
        while not game_done:

            # Each agent takes an action
            # Requires agent to implement act() method.
            actions = dict()
            for agent in [player_0, player_1]:
                if hasattr(agent, "act"):
                    actions[agent.player] = agent.act(step=step, obs=obs[agent.player])

            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(actions)
            # info["state"] contains unobservable game data that agents can't see

            # Check for end of game
            dones = {k: terminated[k] | truncated[k] for k in terminated}
            if dones["player_0"] or dones["player_1"]:
                game_done = True

            # Let agents learn from this experience
            # Requires agent to implement update() method.
            if train:
                for agent in [player_0, player_1]:
                    if hasattr(agent, "update"):
                        agent.update(step=step, obs=obs[agent.player], reward=reward[agent.player], action=actions[agent.player],
                                 terminated=dones[agent.player], next_obs=next_obs[agent.player])

            # Move to next step
            step += 1
            obs = next_obs

        env.close()

        # Stamp names into the replay JSON so the viewer shows them
        try:
            latest = max(glob.glob(os.path.join(replay_save_dir, "*.json")), key=os.path.getmtime)
            inject_names(latest, player_0.name, player_1.name)
        except ValueError:
            pass

if __name__ == "__main__":

    agent_0 = agents.default.default.DefaultAgent("player_0")
    agent_1 = agents.hochstein.agent_1.DQN.DQNAgent("player_1", save_path='agents/hochstein/agent_1/dqn_v1.pth')
    # specify load_path='agents/hochstein/agent_1/dqn_v1.pth' to load agent

    run_agents(agent_0, agent_1,
               replay_save_dir="C:/Data/Datasets/RL/2025_08_28_LuxAI/replays/DQN_v1/run_0",
               train=True,
               games_to_play=10000)

    # Visualize game replays at https://s3vis.lux-ai.org/