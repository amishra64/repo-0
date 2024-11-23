import os
import clr
import openai
from openai import OpenAI
#import System
import numpy as np
import sklearn
import pandas as pd

currDir = os.getcwd()
#print(currDir)

client = OpenAI()

completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": "Write a haiku about recursion in programming."
        }
    ]
)

print(completion.choices[0].message)

# def llm_response(prompt):
#     response = client.chat.completions.create(
#         model='gpt-3.5-turbo',
#         messages=[{'role':'user','content':prompt}],
#         temperature=0
#     )
#     return response.choices[0].message.content

# prompt = '''
# Classify the following review 
# as having either a positive or
# negative sentiment:

# The banana pudding was really tasty!
# '''

# response = llm_response(prompt)
# print(response)