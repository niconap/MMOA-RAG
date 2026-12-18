from reference_functions import get_messages

CONFIGURATIONS = {
    "A": {"modified_prompt": False, "max_new_tokens": 100},
    "B": {"modified_prompt": False, "max_new_tokens": 256},
    "C": {"modified_prompt": True, "max_new_tokens": 100},
    "D": {"modified_prompt": True, "max_new_tokens": 256},
}


def build_generator_messages(question, documents, configuration):

    config = CONFIGURATIONS[configuration]
    messages = get_messages(question, documents)

    if config["modified_prompt"]:
        original = messages[-1]["content"]

        modified = original.replace(
            "as briefly and accurately as possible",
            "as accurately and comprehensively as possible"
        ).replace(
            "brief and accurate answer",
            "complete and accurate answer"
        )

        assert modified != original
        messages[-1]["content"] = modified

    return messages, config["max_new_tokens"]
