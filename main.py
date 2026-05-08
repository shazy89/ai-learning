import re

from together_client import DEFAULT_MODEL, create_client


client = create_client()


class Agent:
    def __init__(self, system: str = "", model: str = DEFAULT_MODEL):
        self.system = system
        self.model = model
        self.messages = []
        if self.system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message: str) -> str:
        self.messages.append({"role": "user", "content": message})
        result = self.execute()
        self.messages.append({"role": "assistant", "content": result})
        return result

    def execute(self) -> str:
        completion = client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=self.messages,
        )
        return completion.choices[0].message.content or ""


prompt = """
You run in a loop of Thought, Action, PAUSE, Observation.
At the end of the loop you output an Answer.
Use Thought to describe your thoughts about the question you have been asked.
Use Action to run one of the actions available to you - then return PAUSE.
Observation will be the result of running those actions.

Your available actions are:

calculate:
e.g. calculate: 4 * 7 / 3
Runs a calculation and returns the number.

average_dog_weight:
e.g. average_dog_weight: Collie
returns average weight of a dog when given the breed

Example session:

Question: How much does a Bulldog weigh?
Thought: I should look up the dog's weight using average_dog_weight.
Action: average_dog_weight: Bulldog
PAUSE

You will be called again with this:

Observation: A Bulldog weighs 51 lbs

You then output:

Answer: A Bulldog weighs 51 lbs
""".strip()


def calculate(expression: str):
    return eval(expression, {"__builtins__": {}}, {})


def average_dog_weight(name: str) -> str:
    cleaned_name = name.strip().lower()
    if cleaned_name == "scottish terrier":
        return "A Scottish Terrier weighs 20 lbs"
    if cleaned_name == "border collie":
        return "A Border Collie weighs 37 lbs"
    if cleaned_name == "toy poodle":
        return "A Toy Poodle weighs 7 lbs"
    if cleaned_name == "bulldog":
        return "A Bulldog weighs 51 lbs"
    return "An average dog weighs 50 lbs"


known_actions = {
    "calculate": calculate,
    "average_dog_weight": average_dog_weight,
}


action_re = re.compile(r"^Action: (\w+): (.*)$")


def query(question: str, max_turns: int = 5):
    turn = 0
    bot = Agent(prompt)
    next_prompt = question

    while turn < max_turns:
        turn += 1
        result = bot(next_prompt)
        print(result)

        actions = [
            action_re.match(line)
            for line in result.split("\n")
            if action_re.match(line)
        ]

        if not actions:
            return result

        action, action_input = actions[0].groups()
        if action not in known_actions:
            raise ValueError(f"Unknown action: {action}: {action_input}")

        print(f" -- running {action} {action_input}")
        observation = known_actions[action](action_input)
        print(f"Observation: {observation}")
        next_prompt = f"Observation: {observation}"

    return None


def hello_world():
    chat_completion = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": "Hello world"}],
    )
    return chat_completion.choices[0].message.content


if __name__ == "__main__":
    print("Simple completion:")
    print(hello_world())
    print()

    question = (
        "I have 2 dogs, a border collie and a scottish terrier. "
        "What is their combined weight?"
    )
    query(question)
