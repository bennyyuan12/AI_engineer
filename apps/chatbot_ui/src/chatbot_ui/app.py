import streamlit as st
import requests
from chatbot_ui.core.config import config
import uuid 

st.set_page_config(
    page_title="Book Keeper",
    layout = 'wide',
    initial_sidebar_state= 'expanded'
)
def get_session_id():
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    return st.session_state.session_id

session_id = get_session_id()

def api_call(method, url, **kwargs):
    try:
        response = getattr(requests, method)(url, **kwargs)
    except requests.exceptions.Timeout:
        return False, {'message': 'The API request timed out. Please try again.'}
    except requests.exceptions.ConnectionError:
        return False, {'message': 'Could not reach the API.'}
    except requests.exceptions.RequestException:
        return False, {'message': 'The API request failed.'}

    try:
        response_data = response.json()
    except requests.exceptions.JSONDecodeError:
        response_data = None

    if not response.ok:
        message = f'API request failed (HTTP {response.status_code}).'
        if isinstance(response_data, dict):
            detail = response_data.get('detail') or response_data.get('message')
            if isinstance(detail, str) and detail:
                message = f'{message} {detail}'
        return False, {'message': message}

    if not isinstance(response_data, dict):
        return False, {'message': 'The API returned an invalid response.'}
    return True, response_data

if 'messages' not in st.session_state:
    st.session_state.messages = [{'role': 'assistant', 'content': 'Ask me for book recommendations.'}]

if 'used_context' not in st.session_state:
    st.session_state.used_context = []

with st.sidebar:
    suggestion_tab, = st.tabs(['Suggestion'])

    with suggestion_tab:
        if st.session_state.used_context:
            for idx, item in enumerate(st.session_state.used_context):
                st.caption(item.get('description','No description'))
                if 'image_url' in item:
                    st.image(item['image_url'], width = 250)
                st.caption(f'Price: {item['price']} USD')
                st.divider()
        else:
            st.info('No suggestion yet')

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

if prompt := st.chat_input('Hello! What books are you looking for?'):
    st.session_state.messages.append({'role':'user', 'content':prompt})
    with st.chat_message('user'):
        st.markdown(prompt)

    with st.chat_message('assistant'):
        status, output = api_call('post', f'{config.API_BASE_URL}/rag', json = {'query':prompt, "thread_id": session_id})
        if not status:
            st.error(output['message'])
            st.stop()

        answer = output.get('answer')
        used_context = output.get('used_context', [])
        if not isinstance(answer, str) or not answer.strip() or not isinstance(used_context, list):
            st.error('The API returned an invalid answer or suggestions.')
            st.stop()

        st.session_state.used_context = used_context
        st.write(answer)

    st.session_state.messages.append({'role': 'assistant', 'content': answer})
    st.rerun()



