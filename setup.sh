cpplib=cpp/
here=$PWD

cd $cpplib
make Z1
make Z2

cd $here
mv $cpplib/_Z1.so python/
mv $cpplib/Z1.py python/Z1_backend.py
mv $cpplib/_Z2.so python/
mv $cpplib/Z2.py python/Z2_backend.py