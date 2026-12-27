cases=[
('Explain the difference between CNN and RNN according to the syllabus.',91),
('What is covered in AD3501?',91),
('What are the program educational objectives?',1),
('What are the course objectives of AD3251?',51),
('Where do I learn to organize information using stacks and queues?',51),
('Which class teaches how to build relational databases and write queries?',65),
('How do we assess the performance of deep nets and tune settings?',91),
('Which neural architecture handles sequences over time?',91),
('What algorithms are taught in AD3351?',67)]
if __name__=='__main__':
 import app
 for q,p in cases:
    pages=[h['page'] for h in app.retrieve(q)[:4]]
    print(p,pages,p in pages)
